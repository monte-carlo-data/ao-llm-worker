"""Provider-agnostic batch execution: concurrency, retry, throttling, abort, result mapping.

Owns everything that is not backend-specific — the thread pool, per-call retry,
throttle back-off via the shared :class:`~llm_worker.throttle.ThrottleGate` (a
throttled row is deferred, not failed), batch-abort handling, JSON parsing of the
input row, and mapping a provider response (or error) into an ``LLMResult`` or
``Deferred``. The backend itself is an injected
:class:`~llm_worker.providers.base.LLMProvider`.
"""

import json
import logging
import threading
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from enum import Enum
from uuid import UUID

from tenacity import (
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from llm_worker.call_context import CallContext, call_context
from llm_worker.clickhouse import LLMInput, LLMResult
from llm_worker.contract import ContractRequest, build_request, resolve_model_ref
from llm_worker.errors import error_fields, redact_infrastructure
from llm_worker.logging_setup import database_log_context
from llm_worker.providers.base import ErrorDisposition, LLMProvider
from llm_worker.throttle import ThrottleGate

logger = logging.getLogger(__name__)

# The main thread waits on row futures in slices of this length. Python runs
# signal handlers on the main thread, and an untimed wait may not wake for a
# signal on every platform, so SIGTERM could otherwise go unhandled until a row
# finishes, which can be a retry backoff or a slow call.
_FUTURES_WAIT_SLICE_SECONDS = 0.5

# Stored on a row for a configuration error in place of the provider's message,
# which names the worker's own setup. Vertex has been seen to answer a very
# large request with the same not-found error, hence the second clause.
CONFIGURATION_HINT = (
    "the model, deployment or endpoint isn't available to the worker, "
    "or the request is too large for the model"
)


class _Stopped(Exception):
    """Raised inside a call attempt when the worker is stopping."""


class _Aborted(Exception):
    """Raised inside a call attempt when another row has aborted the batch."""


class _Paused(Exception):
    """Raised inside a call attempt when the row's model is paused."""


class DeferralReason(Enum):
    """Why a row was left without a result."""

    THROTTLED = "throttled"
    MODEL_PAUSED = "model_paused"
    STOPPING = "stopping"


@dataclass(frozen=True)
class Deferred:
    """A row left without a result, because the backend throttled it, its model
    is paused, or the worker is stopping. The batch stays pending and a later
    turn fetches it again."""

    batch_id: UUID
    row_id: UUID
    model_id: str
    reason: DeferralReason = DeferralReason.THROTTLED
    # The provider's error code for a throttle; empty unless the row was
    # throttled.
    error_code: str = field(default="", compare=False)


# What the executor yields for each row: a result to write, or a deferral.
RowOutcome = LLMResult | Deferred


@dataclass(frozen=True)
class FlushPoint:
    """Marks the point in a page's stream where a stopping worker should write
    the results it holds, while calls are still in flight."""


FLUSH = FlushPoint()

# What a page's stream yields: an outcome per row, and at most one flush point.
StreamItem = RowOutcome | FlushPoint


class BatchExecutor:
    def __init__(
        self,
        provider: LLMProvider,
        max_workers: int,
        retry_max_attempts: int,
        retry_max_backoff: int,
        *,
        throttle_gate: ThrottleGate,
        stop_event: threading.Event,
        max_row_age_seconds: int,
    ):
        self._provider = provider
        # A row whose current age (seconds since insert) plus the longest possible
        # pause would reach this limit fails instead of being deferred again, so
        # its batch can't stay pending indefinitely.
        self._max_row_age_seconds = max_row_age_seconds
        self._max_workers = max_workers
        self._retry_max_attempts = retry_max_attempts
        self._retry_max_backoff = retry_max_backoff
        # Shared by every executor thread, and built from the worker's settings.
        self._gate = throttle_gate
        # Set when the worker is stopping; wakes threads waiting out a retry
        # backoff. The worker's signal handler sets this same event.
        self._stop_event = stop_event

    def model_paused(self, model_id: str) -> bool:
        """Whether calls for ``model_id`` are paused after a throttle."""
        return self._gate.remaining_pause(resolve_model_ref(model_id)) > 0

    def _error_fields(self, exc: BaseException | None) -> dict[str, str | int]:
        """Content-free log fields for a provider error: its type and the
        provider's error code."""
        fields = error_fields(exc)
        if exc is not None:
            fields["error_code"] = self._provider.error_code(exc)
        return fields

    def _public_error(self, exc: BaseException, disposition: ErrorDisposition) -> str:
        """The error stored on a failed row, which the tenant can read.

        A fixed message for the kind of failure, the provider's error code and,
        when there is one, its request id. A ``FAIL_ROW`` error adds the
        provider's message, after :func:`redact_infrastructure`, only when the
        provider says the request itself was invalid; a configuration error adds a
        fixed hint instead, and its message is logged. An exception that isn't a
        provider error (``error_message`` returns None) is reported as
        ``Internal error`` with only its type. An access error's message names the
        worker's credentials, so it's logged instead; an outage's is left out.
        """
        code = self._provider.error_code(exc)
        request_id = self._provider.error_request_id(exc)
        message = self._provider.error_message(exc)
        if disposition == ErrorDisposition.ABORT_BATCH:
            text = f"Provider denied access ({code})"
        elif disposition == ErrorDisposition.RETRY:
            attempts = self._retry_max_attempts
            plural = "" if attempts == 1 else "s"
            text = f"Provider unavailable after {attempts} attempt{plural} ({code})"
        elif message is None:
            # Not a provider error (error_message is None): name only its type.
            return f"Internal error ({type(exc).__name__})"
        else:
            text = f"Provider rejected the request ({code})"
        if request_id:
            text += f", request id {request_id}"
        if disposition != ErrorDisposition.FAIL_ROW:
            return text
        if message and self._provider.message_describes_request(exc):
            redacted = redact_infrastructure(
                message, self._provider.infrastructure_names
            )
            text += f": {redacted}"
        elif self._provider.message_describes_configuration(exc):
            text += f": {CONFIGURATION_HINT}"
        return text

    def _interruptible_sleep(self, seconds: float) -> None:
        self._stop_event.wait(seconds)

    def _call_through_gate(
        self, request: ContractRequest, abort_event: threading.Event | None
    ):
        """One call attempt: defer if the model is paused, otherwise call the
        provider and report the outcome to the gate."""
        # Keyed on the resolved model, so prefixed and bare ids for the same
        # model share one pause, as they share one quota.
        model_id = resolve_model_ref(request.model_id)
        # A stopping worker starts no new calls, leaving the row for the next
        # one, and an aborted batch makes no more calls.
        if self._stop_event.is_set():
            raise _Stopped()
        if abort_event is not None and abort_event.is_set():
            raise _Aborted()
        # A row for a paused model is deferred rather than held, so the thread
        # moves on to rows for other models.
        if self._gate.remaining_pause(model_id) > 0:
            raise _Paused()
        started_at = self._gate.now()
        try:
            response = self._provider.complete(request)
        except Exception as exc:
            if self._provider.classify_error(exc) == ErrorDisposition.THROTTLED:
                pause = self._gate.on_throttle(model_id, started_at)
                if pause is not None:
                    logger.warning(
                        "llm_throttle_pause",
                        extra={
                            "model_id": model_id,
                            "pause_seconds": pause,
                            "error_code": self._provider.error_code(exc),
                        },
                    )
            raise
        self._gate.on_success(model_id, started_at)
        return response

    def _complete_with_retry(
        self, request: ContractRequest, abort_event: threading.Event | None
    ):
        retrying = Retrying(
            # Throttles are not retried here: they defer the row instead, so they
            # never use up its retry budget.
            retry=retry_if_exception(
                lambda exc: (
                    not isinstance(exc, (_Stopped, _Aborted, _Paused))
                    and self._provider.classify_error(exc) == ErrorDisposition.RETRY
                )
            ),
            stop=stop_after_attempt(self._retry_max_attempts),
            wait=wait_exponential(multiplier=1, max=self._retry_max_backoff),
            # Interruptible, so a stopping worker doesn't sit out a backoff.
            sleep=self._interruptible_sleep,
            reraise=True,
            before_sleep=lambda state: logger.warning(
                "llm_retry",
                extra={
                    "attempt": state.attempt_number,
                    "model_id": request.model_id,
                    **self._error_fields(
                        state.outcome.exception() if state.outcome else None
                    ),
                },
            ),
        )
        for attempt in retrying:
            with attempt:
                return self._call_through_gate(request, abort_event)
        raise RuntimeError("Retrying exhausted without result")

    @staticmethod
    def _deferred(
        input_row: LLMInput, reason: DeferralReason, error_code: str = ""
    ) -> Deferred:
        # One throttle pauses the model, so every remaining row on it in the page
        # defers; those log at DEBUG. The batch's batch_deferred line counts them.
        level = logging.DEBUG if reason is DeferralReason.MODEL_PAUSED else logging.INFO
        logger.log(
            level,
            "row_deferred",
            extra={
                "row_id": str(input_row.row_id),
                "batch_id": str(input_row.batch_id),
                "model_id": input_row.model_id,
                "reason": reason.value,
                "error_code": error_code,
                "age_seconds": input_row.age_seconds,
            },
        )
        return Deferred(
            input_row.batch_id,
            input_row.row_id,
            input_row.model_id,
            reason=reason,
            error_code=error_code,
        )

    @staticmethod
    def _aborted_result(input_row: LLMInput) -> LLMResult:
        return LLMResult(
            batch_id=input_row.batch_id,
            row_id=input_row.row_id,
            response="",
            status="failed",
            error="Batch aborted",
        )

    def _too_old_result(
        self, input_row: LLMInput, error_code: str, age_seconds: float
    ) -> LLMResult:
        error = f"throttled and older than {self._max_row_age_seconds} seconds"
        logger.error(
            "row_failed",
            extra={
                "row_id": str(input_row.row_id),
                "error": error,
                "error_code": error_code,
                "age_seconds": age_seconds,
            },
        )
        return LLMResult(
            batch_id=input_row.batch_id,
            row_id=input_row.row_id,
            response="",
            status="failed",
            error=error,
        )

    def invoke(
        self,
        input_row: LLMInput,
        abort_event: threading.Event | None = None,
        *,
        received_at: float | None = None,
        database: str | None = None,
    ) -> RowOutcome:
        """Run one row. ``received_at`` is the gate-clock time the row's page was
        fetched (default: now), so the row's age grows as the worker holds it.
        ``database`` is the tenant database the row came from, for attributing
        its model calls in logs."""
        # Pool threads don't inherit the caller's log context, so set it here.
        with database_log_context(database):
            return self._invoke(input_row, abort_event, received_at, database)

    def _invoke(
        self,
        input_row: LLMInput,
        abort_event: threading.Event | None,
        received_at: float | None,
        database: str | None,
    ) -> RowOutcome:
        if received_at is None:
            received_at = self._gate.now()

        def current_age() -> float:
            return input_row.age_seconds + (self._gate.now() - received_at)

        if abort_event and abort_event.is_set():
            logger.info(
                "row_skipped_abort",
                extra={
                    "row_id": str(input_row.row_id),
                    "batch_id": str(input_row.batch_id),
                },
            )
            return self._aborted_result(input_row)

        try:
            params = json.loads(input_row.params) if input_row.params else {}
            tool_config = (
                json.loads(input_row.tool_config) if input_row.tool_config else {}
            )
            request = build_request(
                input_row.model_id, input_row.prompt, params, tool_config
            )
        except json.JSONDecodeError as e:
            logger.warning(
                "row_invalid_json",
                extra={"row_id": str(input_row.row_id), **error_fields(e)},
            )
            return LLMResult(
                batch_id=input_row.batch_id,
                row_id=input_row.row_id,
                response="",
                status="failed",
                error=f"Invalid JSON in params or tool_config: {e}",
            )
        except (KeyError, TypeError, AttributeError, ValueError) as e:
            logger.warning(
                "row_invalid_contract",
                extra={"row_id": str(input_row.row_id), **error_fields(e)},
            )
            return LLMResult(
                batch_id=input_row.batch_id,
                row_id=input_row.row_id,
                response="",
                status="failed",
                error=f"Malformed params or tool_config: {e}",
            )

        try:
            context = CallContext(
                database, str(input_row.batch_id), str(input_row.row_id)
            )
            with call_context(context):
                response = self._complete_with_retry(request, abort_event)
            logger.info(
                "row_complete",
                extra={
                    "row_id": str(input_row.row_id),
                    "batch_id": str(input_row.batch_id),
                    "model_id": input_row.model_id,
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                },
            )
            return LLMResult(
                batch_id=input_row.batch_id,
                row_id=input_row.row_id,
                response=json.dumps(response.output),
                status="complete",
                error="",
            )
        except _Stopped:
            # Stopping (before a call or during a retry backoff): defer, don't fail.
            return self._deferred(input_row, DeferralReason.STOPPING)
        except _Paused:
            # A row is never failed for its age while its model is paused,
            # whether or not an earlier attempt already ran.
            return self._deferred(input_row, DeferralReason.MODEL_PAUSED)
        except _Aborted:
            return self._aborted_result(input_row)
        except Exception as e:
            disposition = self._provider.classify_error(e)
            if disposition == ErrorDisposition.THROTTLED:
                # An aborted batch completes this turn, so the abort wins.
                if abort_event and abort_event.is_set():
                    return self._aborted_result(input_row)
                age = current_age()
                if age + self._gate.max_pause >= self._max_row_age_seconds:
                    return self._too_old_result(
                        input_row, self._provider.error_code(e), age
                    )
                return self._deferred(
                    input_row, DeferralReason.THROTTLED, self._provider.error_code(e)
                )
            log_fields = self._error_fields(e)
            # An access error's message names the denied principal and resource,
            # and a configuration error's the model, deployment or project the
            # worker asked for, not prompt or output text: logged whole, as the row
            # can't carry it.
            provider_message = self._provider.error_message(e)
            if provider_message and (
                disposition == ErrorDisposition.ABORT_BATCH
                or (
                    disposition == ErrorDisposition.FAIL_ROW
                    and self._provider.message_describes_configuration(e)
                )
            ):
                log_fields["provider_message"] = provider_message
            credential_message = self._provider.credential_error_message(e)
            if credential_message:
                log_fields["credential_message"] = credential_message
            if disposition == ErrorDisposition.ABORT_BATCH and abort_event:
                logger.error(
                    "batch_aborted",
                    extra={
                        "row_id": str(input_row.row_id),
                        "batch_id": str(input_row.batch_id),
                        "model_id": input_row.model_id,
                        **log_fields,
                    },
                )
                abort_event.set()
            else:
                # An internal error's frames show where it happened; the
                # formatter prints them without the exception's message.
                internal = (
                    disposition == ErrorDisposition.FAIL_ROW
                    and provider_message is None
                )
                logger.error(
                    "row_failed",
                    extra={"row_id": str(input_row.row_id), **log_fields},
                    exc_info=e if internal else None,
                )
            return LLMResult(
                batch_id=input_row.batch_id,
                row_id=input_row.row_id,
                response="",
                status="failed",
                error=self._public_error(e, disposition),
            )

    def process_batch_iter(
        self, inputs: list[LLMInput], *, database: str | None = None
    ) -> Iterator[StreamItem]:
        """Run a page of rows, yielding each row's outcome once.

        The first wait after the worker starts stopping yields ``FLUSH``, so the
        consumer can write the results it holds while slow calls drain.
        """
        abort_event = threading.Event()
        flushed = False
        pending_inputs = iter(inputs)
        aborted_rows: list[LLMInput] = []
        # Every row's age is measured from when its page was received.
        received_at = self._gate.now()
        rows_by_id = {row.row_id: row for row in inputs}
        # Deferrals are held back until the page finishes, so an abort that
        # happens later in the page still wins over them.
        deferred: list[Deferred] = []
        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            # Map each in-flight future to its input row so a future cancelled during
            # an abort can still be emitted as an aborted result rather than silently
            # dropped — every row must be yielded exactly once.
            in_flight: dict[Future[RowOutcome], LLMInput] = {}

            def submit(row: LLMInput) -> None:
                future = executor.submit(
                    self.invoke,
                    row,
                    abort_event,
                    received_at=received_at,
                    database=database,
                )
                in_flight[future] = row

            while len(in_flight) < self._max_workers:
                try:
                    submit(next(pending_inputs))
                except StopIteration:
                    break

            while in_flight:
                done, _ = wait(
                    set(in_flight),
                    timeout=_FUTURES_WAIT_SLICE_SECONDS,
                    return_when=FIRST_COMPLETED,
                )
                for future in done:
                    del in_flight[future]
                    outcome = future.result()
                    if isinstance(outcome, Deferred):
                        deferred.append(outcome)
                    else:
                        yield outcome
                if not flushed and self._stop_event.is_set():
                    flushed = True
                    yield FLUSH

                if abort_event.is_set():
                    aborted_rows.extend(list(pending_inputs))
                    break

                while len(in_flight) < self._max_workers:
                    try:
                        submit(next(pending_inputs))
                    except StopIteration:
                        break

            for future in in_flight:
                future.cancel()

            draining: set[Future[RowOutcome]] = set()
            for future, row in in_flight.items():
                if future.cancelled():
                    # Submitted but never started before the abort — report it aborted
                    # (via aborted_rows below) instead of dropping it silently.
                    aborted_rows.append(row)
                else:
                    draining.add(future)

            # Timed waits, like the loop above, so a signal is handled promptly.
            while draining:
                done, draining = wait(
                    draining,
                    timeout=_FUTURES_WAIT_SLICE_SECONDS,
                    return_when=FIRST_COMPLETED,
                )
                for future in done:
                    outcome = future.result()
                    if isinstance(outcome, Deferred):
                        deferred.append(outcome)
                    else:
                        yield outcome
                if not flushed and self._stop_event.is_set():
                    flushed = True
                    yield FLUSH

        for row in aborted_rows:
            logger.info(
                "row_skipped_unsubmitted",
                extra={"row_id": str(row.row_id), "batch_id": str(row.batch_id)},
            )
            yield self._aborted_result(row)

        for outcome in deferred:
            # An aborted batch completes this turn, so the abort wins over a
            # deferral, except for rows left behind because the worker is stopping.
            if abort_event.is_set() and outcome.reason is not DeferralReason.STOPPING:
                yield self._aborted_result(rows_by_id[outcome.row_id])
            else:
                yield outcome

    def process_batch(
        self, inputs: list[LLMInput], *, database: str | None = None
    ) -> list[RowOutcome]:
        return [
            item
            for item in self.process_batch_iter(inputs, database=database)
            if not isinstance(item, FlushPoint)
        ]
