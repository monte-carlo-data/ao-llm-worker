"""Provider-agnostic interface for LLM backends."""

import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import TypeVar

from llm_worker.call_context import call_log_fields
from llm_worker.contract import ContractRequest

logger = logging.getLogger(__name__)

T = TypeVar("T")
ExcT = TypeVar("ExcT", bound=BaseException)

_TEMPERATURE_REJECTION_KEYWORDS = ("not support", "unsupported", "deprecated")

# Stop reasons of a reply that finished on its own. A JSON reply that stopped any
# other way, such as at the token cap or with Bedrock's malformed_model_output, isn't
# a result even when its text parses.
_FINISHED_STOP_REASONS = frozenset({"end_turn", "stop_sequence"})


def is_temperature_rejection_message(message: str) -> bool:
    """True if a backend error message reads like a model rejecting a custom
    temperature outright.

    Genuine rejections read like "`temperature` is deprecated for this model" or
    "model does not support temperature" — as opposed to range/format validation
    errors like "temperature must be between 0.0 and 1.0", which must propagate
    rather than being swallowed and retried without temperature. Shared by every
    adapter so the keyword list can't diverge between clouds; each adapter only
    supplies how to extract the message string from its native exception.
    """
    low = message.lower()
    return "temperature" in low and any(
        keyword in low for keyword in _TEMPERATURE_REJECTION_KEYWORDS
    )


def build_output(
    texts: list[str],
    tool_uses: list[dict],
    *,
    json_output: bool,
    stop_reason: str | None = None,
    refusal_category: str | None = None,
) -> dict:
    """The ``llm_results.response`` envelope for a reply.

    ``output_text`` joins the text blocks. Without JSON outputs, ``tool_uses`` holds
    the tool calls' inputs and is omitted when empty.

    With JSON outputs, the last text block holds the JSON. A reply that finished on
    its own and parses as a JSON object is stored as ``tool_uses[0]``, where a forced
    tool call's input goes. Any other reply still completes the row, without
    ``tool_uses``, and records why: the stop reason, the refusal category when the
    backend gives one, and ``result_error`` unless it's a refusal. A refusal or a
    token-cap stop isn't an API error, so it never fails the row; the monolith drops
    rows without a result.

    Args:
        texts: The reply's text blocks in order. Thinking blocks aren't text
            blocks, so callers leave them out.
    """
    output: dict = {"output_text": "".join(texts)}
    if not json_output:
        if tool_uses:
            output["tool_uses"] = tool_uses
        return output
    if stop_reason != "refusal":
        try:
            parsed = json.loads(texts[-1]) if texts else None
        except ValueError:
            parsed = None
        if not isinstance(parsed, dict):
            output["result_error"] = "reply is not a JSON object"
        elif stop_reason in _FINISHED_STOP_REASONS:
            output["tool_uses"] = [parsed]
            return output
        else:
            output["result_error"] = "reply did not finish"
    output["stop_reason"] = stop_reason or ""
    if refusal_category:
        output["refusal_category"] = refusal_category
    return output


@dataclass
class LLMResponse:
    """Canonical result of a single completion, independent of the backend.

    ``output`` is the envelope written to ``llm_results.response``:
    ``{"output_text": str}`` or ``{"output_text": str, "tool_uses": [...]}``
    (``tool_uses`` omitted when empty). Every adapter must produce this same
    shape so downstream consumers are unaffected by the backend.
    """

    output: dict
    input_tokens: int
    output_tokens: int


class ErrorDisposition(Enum):
    """How the executor should treat a backend error."""

    RETRY = "retry"  # transient — retry the call
    THROTTLED = "throttled"  # backend rate limit or overload — back off
    ABORT_BATCH = "abort_batch"  # e.g. auth failure — abort the whole batch
    FAIL_ROW = "fail_row"  # permanent for this row — fail it, keep going


class LLMProvider(ABC):
    """A pluggable LLM backend.

    A provider translates a single request to its backend and back, and
    classifies its native exceptions. Retry, concurrency, abort handling, and
    result mapping are owned by the executor — not the provider.

    Every backend call a provider makes must go through :meth:`_attributed_call`,
    directly or through :meth:`_complete_with_temperature_fallback`, so each call
    logs one ``llm_call`` line attributed to its row.
    """

    # Request features this provider supports, published in llm_worker_info. The
    # monolith offers a model whose request needs one only when it's listed.
    capabilities: tuple[str, ...] = ()

    # Identifiers from the provider's config, such as a GCP project, removed from
    # any provider message the tenant can read.
    infrastructure_names: tuple[str, ...] = ()

    # Stored on a row for a configuration error in place of the provider's
    # message, which names the worker's own setup.
    configuration_hint: str = (
        "the model, deployment or endpoint isn't available to the worker"
    )

    def __init__(self) -> None:
        # Resolved model refs learned to reject a custom temperature. Per-model,
        # not process-wide: a single provider instance serves many models (it
        # honors request.model_id), and only some models deprecate temperature —
        # a shared flag would needlessly strip determinism from the rest.
        self._omit_temperature: set[str] = set()

    @abstractmethod
    def complete(self, request: ContractRequest) -> LLMResponse:
        """Translate a normalized v1 request to the backend and return the
        canonical response.

        Raises the backend's native exception on failure; does not retry for
        general transient failures (the executor wraps this call with retry
        driven by :meth:`classify_error`). An adapter may still retry once
        internally for a narrow backend-specific concern that only it can
        resolve.
        """

    @abstractmethod
    def classify_error(self, exc: BaseException) -> ErrorDisposition:
        """Map a backend-native exception to an :class:`ErrorDisposition`."""

    def error_code(self, exc: BaseException) -> str:
        """A short, content-free name for ``exc``, for logs. Never the message,
        which may echo request content."""
        return type(exc).__name__

    def error_request_id(self, exc: BaseException) -> str | None:
        """The backend's id for a failed call, when ``exc`` carries one."""
        return None

    def error_message(self, exc: BaseException) -> str | None:
        """The provider's message for ``exc``: the backend's, or a client-side
        validation error's. ``""`` when ``exc`` is a provider error with no message
        to keep, and None when it isn't a provider error at all, which the executor
        reports as an internal error. The message may echo the request or name the
        worker's infrastructure: the executor stores it on a row only when
        :meth:`message_describes_request` says so, after
        :func:`~llm_worker.errors.redact_infrastructure`, and logs it whole only
        for an access error or a configuration error."""
        return None

    def message_describes_request(self, exc: BaseException) -> bool:
        """Whether the provider says the request itself was invalid, such as a
        prompt that's too long. Only then is the message, redacted, stored on the
        row the tenant reads."""
        return False

    def message_describes_configuration(self, exc: BaseException) -> bool:
        """Whether the provider says the model, deployment or endpoint the worker
        asked for is missing or not enabled. The message then names the worker's
        own setup: the executor logs it whole and stores a fixed hint instead."""
        return False

    def credential_error_message(self, exc: BaseException) -> str | None:
        """The message of ``exc`` when it's a failure to get the worker's own
        credentials before any request was sent, otherwise None. The executor
        logs it and never stores it on a row."""
        return None

    def error_retry_attempts(self, exc: BaseException) -> int | None:
        """How many times the SDK retried a failed call inside it, when ``exc``
        says."""
        return None

    def _complete_with_temperature_fallback(
        self,
        model: str,
        *,
        call: Callable[[bool], T],
        exception_type: type[ExcT],
        is_rejection: Callable[[ExcT], bool],
        log_event: str,
        omit_temperature: bool = False,
        resolved_model: str | None = None,
    ) -> T:
        """Shared "try with temperature, learn and retry once without it" state
        machine used by both the Bedrock and Anthropic Messages adapters.

        ``call`` is invoked with a single ``include_temperature`` bool and must
        perform the backend request. On ``exception_type`` raised by ``call``,
        the exception is re-raised unless temperature was included in this
        attempt *and* ``is_rejection`` confirms it was a genuine
        model-does-not-support-temperature rejection (as opposed to e.g. an
        out-of-range validation error) — in which case the model is learned
        into ``self._omit_temperature`` and ``call`` is retried once, without
        temperature.

        ``omit_temperature`` skips temperature for this request without a first
        attempt. Requests with thinking or JSON outputs set it: the models that need
        them reject a custom temperature, and their error message may not match
        ``is_rejection``.
        """
        def logged_call(include_temperature: bool) -> T:
            return self._attributed_call(
                model, resolved_model, include_temperature, call
            )

        if omit_temperature:
            return logged_call(False)
        include_temperature = model not in self._omit_temperature
        try:
            return logged_call(include_temperature)
        except exception_type as exc:
            if not include_temperature or not is_rejection(exc):
                raise
            # Learn that this model rejects a custom temperature and retry once
            # without it. Determinism degrades to the model default here.
            logger.warning(log_event, extra={"model": model})
            self._omit_temperature.add(model)
            return logged_call(False)

    def response_request_id(self, raw_response: object) -> str | None:
        """The backend's id for a successful call, read from its raw response."""
        return None

    def response_retry_attempts(self, raw_response: object) -> int | None:
        """How many times the SDK retried a successful call inside it, read from
        its raw response."""
        return None

    def _attributed_call(
        self,
        model: str,
        resolved_model: str | None,
        include_temperature: bool,
        call: Callable[[bool], T],
    ) -> T:
        """Make one backend call and log it as one ``llm_call`` line: the model,
        the backend's request id, and the outcome, attributed to the current row.
        Never the request or response content.

        The SDK's own retries happen inside the call, so the line carries the
        last attempt's request id, and its duration spans every attempt. When
        the SDK reports how many retries it made, the line carries that too.
        """
        started = time.monotonic()
        try:
            raw_response = call(include_temperature)
        except Exception as exc:
            self._log_call(
                model,
                resolved_model,
                include_temperature,
                started,
                outcome="error",
                request_id=self.error_request_id(exc),
                retry_attempts=self.error_retry_attempts(exc),
                error_code=self.error_code(exc),
            )
            raise
        self._log_call(
            model,
            resolved_model,
            include_temperature,
            started,
            outcome="success",
            request_id=self.response_request_id(raw_response),
            retry_attempts=self.response_retry_attempts(raw_response),
        )
        return raw_response

    @staticmethod
    def _log_call(
        model: str,
        resolved_model: str | None,
        include_temperature: bool,
        started: float,
        *,
        outcome: str,
        request_id: str | None,
        retry_attempts: int | None = None,
        error_code: str | None = None,
    ) -> None:
        fields: dict[str, object] = {
            **call_log_fields(),
            "model_id": model,
            "outcome": outcome,
            "request_id": request_id,
            "temperature_sent": include_temperature,
            "duration_ms": round((time.monotonic() - started) * 1000),
        }
        if resolved_model is not None and resolved_model != model:
            fields["resolved_model"] = resolved_model
        if retry_attempts is not None:
            fields["sdk_retry_attempts"] = retry_attempts
        if error_code is not None:
            fields["error_code"] = error_code
        logger.info("llm_call", extra=fields)


def omits_temperature(request: ContractRequest) -> bool:
    """Whether a request is for a model that rejects a custom temperature."""
    return request.thinking is not None or request.output_format is not None
