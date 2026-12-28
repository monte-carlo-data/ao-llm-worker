"""AWS Bedrock adapter for the LLM worker.

Translates a v1 :class:`~llm_worker.contract.ContractRequest` to the Bedrock
Converse API and back — re-nesting the flat contract tool spec into Bedrock's
`toolSpec`/`inputSchema`/`toolChoice` shape — and classifies botocore/Bedrock
exceptions. Retry and orchestration live in the executor, with one exception:
this adapter retries once internally when the configured cost-attribution
inference-profile ARN turns out to be stale or invalid, falling back to the
bare model id before deferring to the executor's retry loop for everything
else.

A JSON-outputs request maps to Converse's ``outputConfig.textFormat``. Converse has
no fields for Claude's thinking and effort, so they go through
``additionalModelRequestFields`` in the Messages API's own shape. A refusal's
``stop_details`` comes back through ``additionalModelResponseFields``.
"""

import json
import logging
import time

import boto3
from botocore.config import Config
from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    CredentialRetrievalError,
    NoCredentialsError,
    ParamValidationError,
    ReadTimeoutError,
)
from botocore.exceptions import ConnectionError as BotocoreConnectionError

from llm_worker.config import DEFAULT_MAX_WORKERS, BedrockConfig
from llm_worker.contract import ContractRequest, resolve_model_ref
from llm_worker.errors import error_fields
from llm_worker.providers.base import (
    ErrorDisposition,
    LLMProvider,
    LLMResponse,
    build_output,
    is_temperature_rejection_message,
    omits_temperature,
)

logger = logging.getLogger(__name__)

NON_RETRYABLE_ERROR_CODES = {
    "AccessDeniedException",
    "ValidationException",
    "ResourceNotFoundException",
}

RETRYABLE_ERROR_CODES = {
    "InternalServerException",
    "ModelNotReadyException",
    "ServiceUnavailableException",
}

# Quota rejections. Kept apart from RETRYABLE_ERROR_CODES so the executor can
# back off instead of spending the row's retry budget.
THROTTLE_ERROR_CODES = {
    "ThrottlingException",
}

# HTTP statuses botocore's legacy mode retries whatever the error code. The
# client makes one attempt by default, so the executor retries them instead:
# server errors as retries, and too-many-requests and limit-exceeded as
# throttles.
RETRYABLE_HTTP_STATUSES = frozenset({500, 502, 503, 504})
THROTTLE_HTTP_STATUSES = frozenset({429, 509})

# The errors botocore's legacy mode retries. BotocoreConnectionError covers
# endpoint, connect-timeout, TLS and proxy failures.
RETRYABLE_TRANSPORT_ERRORS = (
    BotocoreConnectionError,
    ReadTimeoutError,
    ConnectionClosedError,
)

# Narrower than NON_RETRYABLE_ERROR_CODES: only a missing-ARN signal.
_PROFILE_ARN_ERROR_CODES = {"ResourceNotFoundException"}

# Once a model's configured ARN is seen to be invalid, stop retrying it for
# this long -- self-heals a transient rejection without needing a redeploy,
# while not repeating the doubled-call cost on every single row in between.
_PROFILE_ARN_COOLDOWN_SECONDS = 300

# botocore's default read timeout is 60s, and thinking makes replies longer.
BEDROCK_READ_TIMEOUT_SECONDS = 120


def _error_code(exc: ClientError) -> str:
    return exc.response.get("Error", {}).get("Code", "")


# Rejections of the worker's own credentials or signature, from Bedrock or, on
# an IRSA install, from STS. A signature mismatch's message quotes the request
# as signed, session token included, so none of these messages is stored. Some
# arrive as HTTP 400, so the status alone doesn't catch them.
_CREDENTIAL_ERROR_CODES = frozenset(
    {
        "InvalidSignatureException",
        "SignatureDoesNotMatch",
        "IncompleteSignatureException",
        "ExpiredTokenException",
        "UnrecognizedClientException",
        "MissingAuthenticationTokenException",
        "InvalidClientTokenId",
        "AccessDenied",
        "InvalidIdentityToken",
    }
)
_CREDENTIAL_ERROR_STATUSES = frozenset({401, 403})

# STS's call for the worker's web identity (IRSA).
_WEB_IDENTITY_OPERATION = "AssumeRoleWithWebIdentity"


def _is_credential_error(exc: ClientError) -> bool:
    # Raised while getting credentials (STS, on an IRSA install), not by Bedrock.
    if exc.operation_name != "Converse":
        return True
    code = _error_code(exc)
    if code == "AccessDeniedException":
        return False
    return (
        code in _CREDENTIAL_ERROR_CODES
        or _http_status(exc) in _CREDENTIAL_ERROR_STATUSES
    )


def _is_profile_arn_error(exc: ClientError) -> bool:
    return _error_code(exc) in _PROFILE_ARN_ERROR_CODES


def _http_status(exc: ClientError) -> int | None:
    return exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, ClientError):
        error_code = _error_code(exc)
        if error_code in NON_RETRYABLE_ERROR_CODES:
            return False
        return (
            error_code in RETRYABLE_ERROR_CODES
            or _http_status(exc) in RETRYABLE_HTTP_STATUSES
        )
    return isinstance(exc, RETRYABLE_TRANSPORT_ERRORS)


class BedrockProvider(LLMProvider):
    capabilities = ("output_format", "thinking", "effort")

    def __init__(
        self,
        config: BedrockConfig,
        boto_client=None,
        *,
        max_pool_connections: int = DEFAULT_MAX_WORKERS,
    ):
        super().__init__()
        self._client = boto_client or boto3.client(
            "bedrock-runtime",
            region_name=config.region,
            config=Config(
                read_timeout=BEDROCK_READ_TIMEOUT_SECONDS,
                # Set here, so botocore's AWS_MAX_ATTEMPTS and AWS_RETRY_MODE
                # don't apply.
                retries={
                    "mode": "legacy",
                    "total_max_attempts": config.max_attempts,
                },
                # One connection per worker thread; botocore's default is 10.
                max_pool_connections=max_pool_connections,
            ),
        )
        self._inference_profiles = config.inference_profiles
        self._profile_invalid_since: dict[str, float] = {}
        self._unmapped_models_warned: set[str] = set()

    def complete(self, request: ContractRequest) -> LLMResponse:
        model = resolve_model_ref(request.model_id)
        resolved_model = self._resolve_profile(model)
        try:
            response = self._converse(request, model, resolved_model)
        except ClientError as exc:
            if resolved_model == model or not _is_profile_arn_error(exc):
                raise
            self._profile_invalid_since[model] = time.monotonic()
            logger.warning(
                "bedrock_inference_profile_invalid",
                extra={
                    "model_id": model,
                    "resolved_model": resolved_model,
                    **error_fields(exc),
                    "error_code": self.error_code(exc),
                },
            )
            response = self._converse(request, model, model)
        usage = response.get("usage", {})
        return LLMResponse(
            output=_extract_output(
                response, json_output=request.output_format is not None
            ),
            input_tokens=usage.get("inputTokens", 0),
            output_tokens=usage.get("outputTokens", 0),
        )

    def _resolve_profile(self, model: str) -> str:
        invalid_since = self._profile_invalid_since.get(model)
        if (
            invalid_since is not None
            and time.monotonic() - invalid_since < _PROFILE_ARN_COOLDOWN_SECONDS
        ):
            return model
        if model not in self._inference_profiles:
            if model not in self._unmapped_models_warned:
                self._unmapped_models_warned.add(model)
                logger.warning(
                    "bedrock_inference_profile_unmapped",
                    extra={"model_id": model},
                )
            return model
        return self._inference_profiles[model]

    def _converse(self, request: ContractRequest, model: str, resolved_model: str):
        # `model` (stable, never an ARN) keys the temperature-fallback learned
        # state so it isn't lost when resolution flips between ARN/bare id.
        return self._complete_with_temperature_fallback(
            model,
            call=lambda include_temperature: self._client.converse(
                **_build_converse_kwargs(
                    request, resolved_model, include_temperature=include_temperature
                )
            ),
            exception_type=ClientError,
            is_rejection=_is_temperature_rejection,
            log_event="bedrock_temperature_unsupported",
            omit_temperature=omits_temperature(request),
            resolved_model=resolved_model,
        )

    def classify_error(self, exc: BaseException) -> ErrorDisposition:
        if isinstance(exc, ClientError):
            if _error_code(exc) == "AccessDeniedException":
                return ErrorDisposition.ABORT_BATCH
            if _error_code(exc) in THROTTLE_ERROR_CODES:
                return ErrorDisposition.THROTTLED
        if _is_retryable(exc):
            return ErrorDisposition.RETRY
        # After the code checks, so ModelNotReadyException, a 429, keeps its retry.
        if (
            isinstance(exc, ClientError)
            and _error_code(exc) not in NON_RETRYABLE_ERROR_CODES
            and _http_status(exc) in THROTTLE_HTTP_STATUSES
        ):
            return ErrorDisposition.THROTTLED
        return ErrorDisposition.FAIL_ROW

    def response_request_id(self, raw_response: object) -> str | None:
        return _request_id(raw_response) if isinstance(raw_response, dict) else None

    def error_request_id(self, exc: BaseException) -> str | None:
        if isinstance(exc, ClientError):
            return _request_id(exc.response)
        return None

    def error_message(self, exc: BaseException) -> str | None:
        if isinstance(exc, ClientError):
            if _is_credential_error(exc):
                return ""
            return str(exc.response.get("Error", {}).get("Message", ""))
        # botocore checks the request against Bedrock's schema before sending it.
        if isinstance(exc, ParamValidationError):
            return str(exc)
        return None

    def message_describes_request(self, exc: BaseException) -> bool:
        if isinstance(exc, ParamValidationError):
            return True
        return (
            isinstance(exc, ClientError)
            and _error_code(exc) == "ValidationException"
            and not _is_credential_error(exc)
        )

    def message_describes_configuration(self, exc: BaseException) -> bool:
        return (
            isinstance(exc, ClientError)
            and _error_code(exc) == "ResourceNotFoundException"
            and not _is_credential_error(exc)
        )

    def credential_error_message(self, exc: BaseException) -> str | None:
        if isinstance(exc, (NoCredentialsError, CredentialRetrievalError)):
            return str(exc)
        # STS refusing the worker's web identity (IRSA). The call is unsigned, so
        # its message can't quote a session token.
        if (
            isinstance(exc, ClientError)
            and exc.operation_name == _WEB_IDENTITY_OPERATION
        ):
            return str(exc.response.get("Error", {}).get("Message", ""))
        return None

    def response_retry_attempts(self, raw_response: object) -> int | None:
        if isinstance(raw_response, dict):
            return _retry_attempts(raw_response)
        return None

    def error_retry_attempts(self, exc: BaseException) -> int | None:
        if isinstance(exc, ClientError):
            return _retry_attempts(exc.response)
        return None

    def error_code(self, exc: BaseException) -> str:
        if isinstance(exc, ClientError):
            code = _error_code(exc)
            if code:
                return code
        return super().error_code(exc)


def _request_id(response) -> str | None:
    return response.get("ResponseMetadata", {}).get("RequestId") or None


def _retry_attempts(response) -> int | None:
    # botocore counts the retries it made inside the call: 0 when the first
    # attempt answered.
    attempts = response.get("ResponseMetadata", {}).get("RetryAttempts")
    return attempts if isinstance(attempts, int) else None


def _is_temperature_rejection(exc: ClientError) -> bool:
    error = exc.response.get("Error", {})
    if error.get("Code") != "ValidationException":
        return False
    return is_temperature_rejection_message(str(error.get("Message", "")))


def _build_converse_kwargs(
    request: ContractRequest,
    model: str | None = None,
    *,
    include_temperature: bool = True,
) -> dict:
    inference_config: dict = {"maxTokens": request.max_output_tokens}
    if include_temperature:
        inference_config["temperature"] = request.temperature
    kwargs = {
        "modelId": model if model is not None else resolve_model_ref(request.model_id),
        "messages": [{"role": "user", "content": [{"text": request.prompt}]}],
        "inferenceConfig": inference_config,
    }
    if request.tools:
        kwargs["toolConfig"] = _build_tool_config(request)
    if request.output_format is not None:
        kwargs["outputConfig"] = _build_output_config(request)
        # A refusal comes back as stopReason content_filtered, which Bedrock
        # guardrails use too. Claude's stop_details tells them apart.
        kwargs["additionalModelResponseFieldPaths"] = ["/stop_details"]
    additional_fields: dict = {}
    if request.thinking is not None:
        additional_fields["thinking"] = {"type": request.thinking}
    if request.effort is not None:
        additional_fields["output_config"] = {"effort": request.effort}
    if additional_fields:
        kwargs["additionalModelRequestFields"] = additional_fields
    return kwargs


def _build_output_config(request: ContractRequest) -> dict:
    output_format = request.output_format
    assert output_format is not None
    # Converse takes the schema as a JSON string.
    json_schema: dict = {
        "schema": json.dumps(output_format.schema),
        "name": output_format.name,
    }
    if output_format.description:
        json_schema["description"] = output_format.description
    return {
        "textFormat": {
            "type": "json_schema",
            "structure": {"jsonSchema": json_schema},
        }
    }


def _build_tool_config(request: ContractRequest) -> dict:
    tools = []
    for tool in request.tools:
        spec: dict = {"name": tool.name, "inputSchema": {"json": tool.input_schema}}
        if tool.description:
            spec["description"] = tool.description
        tools.append({"toolSpec": spec})

    tool_config: dict = {"tools": tools}
    if request.forced_tool:
        tool_config["toolChoice"] = {"tool": {"name": request.forced_tool}}
    return tool_config


def _extract_output(response: dict, *, json_output: bool = False) -> dict:
    output_message = response.get("output", {}).get("message", {})
    content = output_message.get("content", [])

    # Thinking arrives as ``reasoningContent`` blocks, which have no ``text`` key.
    texts: list[str] = []
    tool_uses = []
    for block in content:
        if block.get("text"):
            texts.append(block["text"])
        elif block.get("toolUse"):
            tool_use = block["toolUse"]
            if "input" in tool_use:
                tool_uses.append(tool_use["input"])
    stop_reason = response.get("stopReason")
    refusal_category = None
    stop_details = response.get("additionalModelResponseFields", {}).get("stop_details")
    if isinstance(stop_details, dict) and stop_details.get("type") == "refusal":
        stop_reason = "refusal"
        refusal_category = stop_details.get("category")
    return build_output(
        texts,
        tool_uses,
        json_output=json_output,
        stop_reason=stop_reason,
        refusal_category=refusal_category,
    )
