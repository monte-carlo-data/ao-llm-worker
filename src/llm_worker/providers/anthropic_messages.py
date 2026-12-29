"""Shared Anthropic Messages API adapter.

Claude on Vertex AI (``AnthropicVertex``) and Microsoft Foundry
(``AnthropicFoundry``) both speak the Anthropic Messages API, so the
request/response translation and error classification are identical — only
client construction differs. That shared logic lives here; the concrete
:mod:`~llm_worker.providers.vertex` and :mod:`~llm_worker.providers.foundry`
adapters are thin subclasses that only build their client.

Like the Bedrock adapter, this honors the row's ``model_id`` (resolved via
:func:`~llm_worker.contract.resolve_model_ref`) rather than a configured model.

Anthropic's tool-use API takes the flat ``{name, description, input_schema}``
shape and ``{"type": "tool", "name": ...}`` choice — which is the MC contract
v1 shape verbatim — so tool translation here is near-passthrough. Most Claude
models accept ``temperature=0``, but some (e.g. Opus 4.8 on Foundry) reject a
custom temperature outright — so this adapter learns, per model, to drop it and
retry (see :meth:`AnthropicMessagesProvider.complete`).

A JSON-outputs request maps to ``output_config.format``, thinking to ``thinking``,
and effort to ``output_config.effort``.
"""

from anthropic import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    PermissionDeniedError,
    RateLimitError,
)

from llm_worker.contract import ContractRequest, resolve_model_ref
from llm_worker.providers.base import (
    ErrorDisposition,
    LLMProvider,
    LLMResponse,
    build_output,
    is_temperature_rejection_message,
    omits_temperature,
)


class AnthropicMessagesProvider(LLMProvider):
    """Base adapter for backends that speak the Anthropic Messages API."""

    capabilities = ("output_format", "thinking", "effort")

    def __init__(self, client):
        super().__init__()
        self._client = client

    def complete(self, request: ContractRequest) -> LLMResponse:
        model = resolve_model_ref(request.model_id)
        response = self._complete_with_temperature_fallback(
            model,
            call=lambda include_temperature: self._client.messages.create(
                **_build_kwargs(request, model, include_temperature=include_temperature)
            ),
            exception_type=BadRequestError,
            is_rejection=_is_temperature_rejection,
            log_event="anthropic_temperature_unsupported",
            omit_temperature=omits_temperature(request),
        )
        return _to_llm_response(response, request)

    def response_request_id(self, raw_response: object) -> str | None:
        return getattr(raw_response, "_request_id", None)

    def error_request_id(self, exc: BaseException) -> str | None:
        return exc.request_id if isinstance(exc, APIStatusError) else None

    def error_message(self, exc: BaseException) -> str | None:
        if not isinstance(exc, APIStatusError):
            return None
        # The backend's message, read from the body: the SDK's own message is the
        # status and the raw body. A gateway may put the message at the top level.
        # Any other body (HTML, plain text, none) gives an empty message, so the
        # row keeps only the fixed text.
        error = _error_object(exc)
        if isinstance(error.get("message"), str):
            return error["message"]
        body = _body(exc)
        if isinstance(body.get("message"), str):
            return body["message"]
        return ""

    def message_describes_request(self, exc: BaseException) -> bool:
        # Claude's own rejection of the request, at any status (a 413 carries it
        # too), or Google's for a Google-shaped body.
        if not isinstance(exc, APIStatusError):
            return False
        error = _error_object(exc)
        return (
            error.get("type") == "invalid_request_error"
            or error.get("status") == "INVALID_ARGUMENT"
        )

    def message_describes_configuration(self, exc: BaseException) -> bool:
        # A configuration error: any 404, whatever its body (a gateway's own
        # included); a not_found_error, such as Foundry's DeploymentNotFound; or
        # Google's NOT_FOUND or FAILED_PRECONDITION, which Vertex also uses for a
        # request over its size limit.
        if not isinstance(exc, APIStatusError):
            return False
        error = _error_object(exc)
        return (
            exc.status_code == 404
            or error.get("type") == "not_found_error"
            or error.get("status") in _CONFIGURATION_STATUSES
        )

    def classify_error(self, exc: BaseException) -> ErrorDisposition:
        # Classify server errors by status code: the clients map them to
        # different classes (the Vertex client raises InternalServerError for
        # 529, and classes outside InternalServerError for 503 and 504).
        status = exc.status_code if isinstance(exc, APIStatusError) else None
        # 429 is a quota rejection and 529 is backend overload: both mean back off.
        if isinstance(exc, RateLimitError) or status == 529:
            return ErrorDisposition.THROTTLED
        if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
            return ErrorDisposition.ABORT_BATCH
        if isinstance(exc, (APIConnectionError, APITimeoutError)) or (
            status is not None and status >= 500
        ):
            return ErrorDisposition.RETRY
        # The client makes one attempt by default, so the executor follows the
        # retry rules the SDK would: a response's x-should-retry header first,
        # then the status.
        should_retry = (
            exc.response.headers.get("x-should-retry")
            if isinstance(exc, APIStatusError)
            else None
        )
        if should_retry == "true" or (
            should_retry != "false" and status in _RETRYABLE_STATUSES
        ):
            return ErrorDisposition.RETRY
        return ErrorDisposition.FAIL_ROW  # BadRequestError, NotFoundError, other


# Statuses below 500 that the SDK retries, besides 429 (a throttle): request
# timeout and lock conflict.
_RETRYABLE_STATUSES = frozenset({408, 409})

# Google error statuses for a model or project the worker can't use.
_CONFIGURATION_STATUSES = frozenset({"NOT_FOUND", "FAILED_PRECONDITION"})


def _body(exc: APIStatusError) -> dict:
    """The error's JSON body, or {} when it has none. A Google-shaped body may
    come wrapped in a list."""
    body = exc.body[0] if isinstance(exc.body, list) and exc.body else exc.body
    return body if isinstance(body, dict) else {}


def _error_object(exc: APIStatusError) -> dict:
    """The body's ``error`` object: Claude's ``{type, message}``, Google's
    ``{code, message, status}`` or Azure's ``{type, code, message}``; {} when the
    body has none."""
    error = _body(exc).get("error")
    return error if isinstance(error, dict) else {}


def _is_temperature_rejection(exc: BadRequestError) -> bool:
    return is_temperature_rejection_message(str(exc))


def _build_kwargs(
    request: ContractRequest, model: str, *, include_temperature: bool
) -> dict:
    kwargs: dict = {
        "model": model,
        "max_tokens": request.max_output_tokens,
        "messages": [{"role": "user", "content": request.prompt}],
    }
    if include_temperature:
        kwargs["temperature"] = request.temperature
    if request.tools:
        kwargs["tools"] = [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in request.tools
        ]
        if request.forced_tool:
            kwargs["tool_choice"] = {"type": "tool", "name": request.forced_tool}
    output_config: dict = {}
    if request.output_format is not None:
        # The Messages API takes only the schema; name and description are for Bedrock.
        output_config["format"] = {
            "type": "json_schema",
            "schema": request.output_format.schema,
        }
    if request.effort is not None:
        output_config["effort"] = request.effort
    if output_config:
        kwargs["output_config"] = output_config
    if request.thinking is not None:
        kwargs["thinking"] = {"type": request.thinking}
    return kwargs


def _to_llm_response(response, request: ContractRequest) -> LLMResponse:
    texts: list[str] = []
    tool_uses = []
    for block in response.content:
        if block.type == "text":
            texts.append(block.text)
        elif block.type == "tool_use":
            tool_uses.append(block.input)
    output = build_output(
        texts,
        tool_uses,
        json_output=request.output_format is not None,
        stop_reason=getattr(response, "stop_reason", None),
        refusal_category=_refusal_category(response),
    )

    usage = response.usage
    return LLMResponse(
        output=output,
        input_tokens=usage.input_tokens if usage else 0,
        output_tokens=usage.output_tokens if usage else 0,
    )


def _refusal_category(response) -> str | None:
    stop_details = getattr(response, "stop_details", None)
    return getattr(stop_details, "category", None) if stop_details else None
