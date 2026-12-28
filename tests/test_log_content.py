"""Logs never carry an exception's message.

A provider or ClickHouse error message can echo prompt text, model output, or
SQL with row data. Each test raises an error whose message holds a marker string
and checks the marker is absent from every formatted log line. A provider's access
or configuration error, and a failure to get credentials, are the exceptions,
covered in ``test_public_error``.
"""

import logging
import threading
from collections.abc import Callable
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from botocore.exceptions import ClientError
from clickhouse_connect.driver.exceptions import DatabaseError, OperationalError

from llm_worker.clickhouse import LLMInput, LLMResult
from llm_worker.config import BedrockConfig
from llm_worker.contract import build_request
from llm_worker.errors import error_fields, is_fatal, is_transient
from llm_worker.executor import BatchExecutor
from llm_worker.logging_setup import JSONFormatter
from llm_worker import main
from tests.service_helpers import OneTenantService
from llm_worker.main import WorkerInfo
from llm_worker.providers.base import ErrorDisposition, LLMProvider, LLMResponse
from llm_worker.providers.bedrock import BedrockProvider
from llm_worker.throttle import ThrottleGate

MARKER = "secret-prompt-text-7f3a"
BATCH = UUID(int=1)


def _clickhouse_error() -> DatabaseError:
    return DatabaseError(
        "Received ClickHouse exception, code: 60, server response: Code: 60. "
        f"DB::Exception: Unknown table near '{MARKER}' (for url http://ch:8123)"
    )


@pytest.fixture
def logged(caplog: pytest.LogCaptureFixture) -> Callable[[], str]:
    """Return every captured record as the JSON line the worker would write."""
    caplog.set_level(logging.DEBUG)
    formatter = JSONFormatter()
    return lambda: "\n".join(formatter.format(r) for r in caplog.records)


class TestErrorFields:
    def test_names_the_type(self) -> None:
        assert error_fields(ValueError(MARKER)) == {"error_type": "ValueError"}

    def test_reads_the_clickhouse_code_without_the_message(self) -> None:
        assert error_fields(_clickhouse_error()) == {
            "error_type": "DatabaseError",
            "clickhouse_code": 60,
        }

    def test_clickhouse_error_without_a_code(self) -> None:
        assert error_fields(DatabaseError(f"connection lost {MARKER}")) == {
            "error_type": "DatabaseError"
        }

    def test_no_exception(self) -> None:
        assert error_fields(None) == {"error_type": "unknown"}


class _Failure(Exception):
    pass


class _Retryable(Exception):
    pass


class _Auth(Exception):
    pass


class _Provider(LLMProvider):
    _DISPOSITIONS = {
        _Retryable: ErrorDisposition.RETRY,
        _Auth: ErrorDisposition.ABORT_BATCH,
    }

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self._error = error

    def complete(self, request) -> LLMResponse:
        raise self._error

    def classify_error(self, exc: BaseException) -> ErrorDisposition:
        return self._DISPOSITIONS.get(type(exc), ErrorDisposition.FAIL_ROW)


def _executor(provider: LLMProvider, retry_max_attempts: int = 1) -> BatchExecutor:
    return BatchExecutor(
        provider,
        2,
        retry_max_attempts,
        0,
        throttle_gate=ThrottleGate(0.01, 0.01),
        stop_event=threading.Event(),
        max_row_age_seconds=600,
    )


def _row(row: int = 1) -> LLMInput:
    return LLMInput(BATCH, UUID(int=row), "model-1", "hello", "{}", "")


class TestExecutorLogs:
    def test_failed_row(self, logged: Callable[[], str]) -> None:
        result = _executor(_Provider(_Failure(MARKER))).invoke(_row())

        assert result.error == "Internal error (_Failure)"
        assert "row_failed" in logged()
        assert '"error_type": "_Failure"' in logged()
        # The frames are logged, without the message.
        assert '"exception": "Traceback' in logged()
        assert MARKER not in logged()

    def test_rejected_request(self, logged: Callable[[], str]) -> None:
        client = MagicMock()
        client.converse.side_effect = ClientError(
            {"Error": {"Code": "ValidationException", "Message": MARKER}},
            "Converse",
        )
        provider = BedrockProvider(BedrockConfig(region="us-east-1"), boto_client=client)

        result = _executor(provider).invoke(_row())

        # The provider says the request was invalid, so the tenant's own results
        # table keeps its message.
        assert MARKER in result.error
        assert "row_failed" in logged()
        assert MARKER not in logged()

    def test_retry(self, logged: Callable[[], str]) -> None:
        _executor(_Provider(_Retryable(MARKER)), retry_max_attempts=2).invoke(_row())

        assert "llm_retry" in logged()
        assert MARKER not in logged()

    def test_aborted_batch(self, logged: Callable[[], str]) -> None:
        list(_executor(_Provider(_Auth(MARKER))).process_batch_iter([_row()]))

        assert "batch_aborted" in logged()
        assert MARKER not in logged()


def _service(ch: MagicMock) -> OneTenantService:
    executor = MagicMock()
    executor.process_batch_iter = MagicMock(return_value=iter(()))
    return OneTenantService(
        ch,
        executor,
        0.01,
        worker_info=WorkerInfo("aws", "bedrock", ()),
        stop_event=threading.Event(),
    )


class TestServiceLogs:
    def test_tenant_error(self, logged: Callable[[], str]) -> None:
        ch = MagicMock()
        service = _service(ch)

        def fail_then_stop() -> list[UUID]:
            service.stop()
            raise _clickhouse_error()

        ch.get_pending_batches.side_effect = fail_then_stop
        service.run()

        assert "tenant_error" in logged()
        assert '"clickhouse_code": 60' in logged()
        assert MARKER not in logged()

    def test_worker_info_write_failure(self, logged: Callable[[], str]) -> None:
        ch = MagicMock()
        ch.write_worker_info.side_effect = _clickhouse_error()

        _service(ch)._maybe_publish_worker_info()

        assert "worker_info_write_failed" in logged()
        assert MARKER not in logged()

    def test_results_write_retry(self, logged: Callable[[], str]) -> None:
        ch = MagicMock()
        ch.write_results.side_effect = [_clickhouse_error(), None]
        result = LLMResult(BATCH, UUID(int=1), "{}", "complete", "")

        _service(ch)._write_results_with_retry([result])

        assert "results_write_retry" in logged()
        assert MARKER not in logged()

    def test_batch_status_write_retry(self, logged: Callable[[], str]) -> None:
        ch = MagicMock()
        ch.write_batch_status.side_effect = [_clickhouse_error(), None]

        _service(ch)._write_batch_status_with_retry(BATCH, "complete", 1, 1, 0)

        assert "batch_status_write_retry" in logged()
        assert MARKER not in logged()


def test_bedrock_stale_profile_fallback(logged: Callable[[], str]) -> None:
    client = MagicMock()
    client.converse.side_effect = [
        ClientError(
            {"Error": {"Code": "ResourceNotFoundException", "Message": MARKER}},
            "Converse",
        ),
        {
            "output": {"message": {"content": [{"text": "ok"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1},
        },
    ]
    provider = BedrockProvider(
        BedrockConfig(
            region="us-east-1",
            inference_profiles={"model-1": "arn:aws:bedrock:us-east-1:0:profile/x"},
        ),
        boto_client=client,
    )

    provider.complete(build_request("model-1", "hello", {}, {}))

    assert "bedrock_inference_profile_invalid" in logged()
    assert '"error_code": "ResourceNotFoundException"' in logged()
    assert MARKER not in logged()


def _raise_chained() -> None:
    try:
        raise KeyError(MARKER)
    except KeyError as exc:
        raise RuntimeError(MARKER) from exc


class TestTracebacks:
    def test_exc_info_keeps_types_and_frames_without_messages(
        self, logged: Callable[[], str]
    ) -> None:
        try:
            _raise_chained()
        except RuntimeError:
            logging.getLogger("llm_worker.test").exception("unexpected")

        assert "builtins.KeyError" in logged()
        assert "builtins.RuntimeError" in logged()
        assert "_raise_chained" in logged()
        assert MARKER not in logged()

    def test_crash_logs_without_the_message_and_exits_non_zero(
        self, logged: Callable[[], str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(main, "_run", _raise_chained)

        with pytest.raises(SystemExit) as exit_info:
            main.run()

        assert exit_info.value.code == 1
        assert "worker_crashed" in logged()
        assert '"error_type": "RuntimeError"' in logged()
        assert "_raise_chained" in logged()
        assert MARKER not in logged()


class TestErrorClassification:
    @pytest.mark.parametrize(
        ("exc", "fatal", "transient"),
        [
            (DatabaseError("Received ClickHouse exception, code: 516, x"), True, False),
            (DatabaseError("Received ClickHouse exception, code: 210, x"), False, True),
            (DatabaseError("Received ClickHouse exception, code: 159, x"), False, True),
            (OperationalError("connection refused"), False, True),
            (DatabaseError("Received ClickHouse exception, code: 497, x"), False, False),
            (DatabaseError("Received ClickHouse exception, code: 62, x"), False, False),
            (RuntimeError("bug"), False, False),
        ],
        ids=["auth", "network", "timeout", "connection", "denied", "syntax", "other"],
    )
    def test_classifies(self, exc: Exception, fatal: bool, transient: bool) -> None:
        assert (is_fatal(exc), is_transient(exc)) == (fatal, transient)
