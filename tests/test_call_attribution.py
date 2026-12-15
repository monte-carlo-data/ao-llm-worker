"""Every backend call logs one ``llm_call`` line attributed to its row.

Rows run concurrently in the executor's pool threads, so each record must carry
its own row's database, batch and row, never a neighbour's.
"""

import logging
import threading
from collections import defaultdict
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from botocore.exceptions import ClientError

from tests.service_helpers import run_batch_to_end
from llm_worker.clickhouse import LLMInput
from llm_worker.config import BedrockConfig
from llm_worker.executor import BatchExecutor
from llm_worker.main import TenantWorker, WorkerInfo
from llm_worker.providers.bedrock import BedrockProvider
from llm_worker.throttle import ThrottleGate

DATABASE = "tenant_a"
BATCH = UUID(int=7)
PROFILE_ARN = "arn:aws:bedrock:us-east-1:000000000000:application-inference-profile/p"

# Each row's prompt picks how the fake backend answers it.
PLAIN, RETRY, TEMPERATURE, STALE_PROFILE = "plain", "retry", "temperature", "stale"
ROWS = {
    PLAIN: (UUID(int=1), "model-1"),
    RETRY: (UUID(int=2), "model-1"),
    TEMPERATURE: (UUID(int=3), "model-2"),
    STALE_PROFILE: (UUID(int=4), "profiled-model"),
}


# How many retries botocore reports it made inside a failed call.
ERROR_RETRY_ATTEMPTS = 4


def _client_error(code: str, message: str, request_id: str) -> ClientError:
    return ClientError(
        {
            "Error": {"Code": code, "Message": message},
            "ResponseMetadata": {
                "RequestId": request_id,
                "RetryAttempts": ERROR_RETRY_ATTEMPTS,
            },
        },
        "Converse",
    )


class _FakeBedrock:
    """Answers each row's calls in turn and records the request id it returns."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._calls: dict[str, int] = defaultdict(int)
        self.request_ids: dict[str, list[str]] = defaultdict(list)
        # Hold every row until all are in flight, so the calls overlap.
        self._all_started = threading.Barrier(len(ROWS), timeout=5)

    def converse(self, **kwargs: object) -> dict:
        prompt = kwargs["messages"][0]["content"][0]["text"]  # type: ignore[index]
        with self._lock:
            self._calls[prompt] += 1
            attempt = self._calls[prompt]
            request_id = f"req-{prompt}-{attempt}"
            self.request_ids[prompt].append(request_id)
        if attempt == 1:
            self._all_started.wait()
        if prompt == RETRY and attempt == 1:
            raise _client_error("ServiceUnavailableException", "busy", request_id)
        if prompt == TEMPERATURE and attempt == 1:
            raise _client_error(
                "ValidationException",
                "temperature is not supported for this model",
                request_id,
            )
        if prompt == STALE_PROFILE and attempt == 1:
            raise _client_error("ResourceNotFoundException", "gone", request_id)
        return {
            "output": {"message": {"content": [{"text": "ok"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1},
            "ResponseMetadata": {"RequestId": request_id, "RetryAttempts": 0},
        }


def _executor(backend: _FakeBedrock) -> BatchExecutor:
    provider = BedrockProvider(
        BedrockConfig(
            region="us-east-1", inference_profiles={"profiled-model": PROFILE_ARN}
        ),
        boto_client=backend,
    )
    return BatchExecutor(
        provider,
        len(ROWS),
        3,
        0,
        throttle_gate=ThrottleGate(0.01, 0.01),
        stop_event=threading.Event(),
        max_row_age_seconds=600,
    )


def _inputs() -> list[LLMInput]:
    return [
        LLMInput(BATCH, row_id, model_id, prompt, "{}", "")
        for prompt, (row_id, model_id) in ROWS.items()
    ]


def test_every_call_is_attributed_to_its_own_row(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    backend = _FakeBedrock()

    results = _executor(backend).process_batch(_inputs(), database=DATABASE)

    assert {r.status for r in results} == {"complete"}
    calls = [r for r in caplog.records if r.getMessage() == "llm_call"]
    by_row: dict[str, list[logging.LogRecord]] = defaultdict(list)
    for record in calls:
        by_row[record.row_id].append(record)

    for prompt, (row_id, model_id) in ROWS.items():
        records = by_row[str(row_id)]
        # One line per backend call, with the request id that call returned.
        assert [r.request_id for r in records] == backend.request_ids[prompt]
        for record in records:
            assert record.sdk_retry_attempts == (
                0 if record.outcome == "success" else ERROR_RETRY_ATTEMPTS
            )
            assert record.database == DATABASE
            assert record.batch_id == str(BATCH)
            assert record.model_id == model_id

    assert [r.outcome for r in by_row[str(ROWS[PLAIN][0])]] == ["success"]
    retry = by_row[str(ROWS[RETRY][0])]
    assert [r.outcome for r in retry] == ["error", "success"]
    assert retry[0].error_code == "ServiceUnavailableException"
    temperature = by_row[str(ROWS[TEMPERATURE][0])]
    assert [r.temperature_sent for r in temperature] == [True, False]
    stale = by_row[str(ROWS[STALE_PROFILE][0])]
    assert [r.outcome for r in stale] == ["error", "success"]
    assert stale[0].resolved_model == PROFILE_ARN
    assert not hasattr(stale[1], "resolved_model")


def test_the_service_passes_its_database() -> None:
    ch = MagicMock()
    ch.database = DATABASE
    ch.batch_page_size = 100
    ch.get_batch_rows.side_effect = [_inputs()[:1], []]
    ch.get_batch_counts.return_value = (1, 1, 0)
    executor = MagicMock()
    executor.process_batch_iter.return_value = iter(())
    service = TenantWorker(
        ch,
        executor,
        0.01,
        worker_info=WorkerInfo("aws", "bedrock", ()),
        stop_event=threading.Event(),
    )

    run_batch_to_end(service, BATCH)

    assert executor.process_batch_iter.call_args.kwargs == {"database": DATABASE}
