"""The service serving several tenants: rotation, isolation and failures."""

import io
import json
import logging
import threading
from collections.abc import Callable, Iterator
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from botocore.exceptions import ClientError
from clickhouse_connect.driver.exceptions import DatabaseError

from llm_worker.clickhouse import LLMInput, LLMResult, PendingBatch
from llm_worker.config import BedrockConfig
from llm_worker.executor import BatchExecutor
from llm_worker.logging_setup import JSONFormatter
from llm_worker.main import LLMWorkerService, WorkerInfo
from llm_worker.providers.bedrock import BedrockProvider
from llm_worker.tenants import TenantRegistry
from llm_worker.throttle import ThrottleGate

WORKER_INFO = WorkerInfo("aws", "bedrock", ())
TENANT_A, TENANT_B = "tenant_a", "tenant_b"
BATCH_A, BATCH_B = UUID(int=0xA), UUID(int=0xB)


def _clickhouse_error(code: int) -> DatabaseError:
    return DatabaseError(f"Received ClickHouse exception, code: {code}, server response: x")


def _pending(*batch_ids: UUID) -> list[PendingBatch]:
    return [PendingBatch(b, -100, True) for b in batch_ids]


def _row(batch_id: UUID, n: int, prompt: str = "hi") -> LLMInput:
    return LLMInput(batch_id, UUID(int=batch_id.int * 100 + n), "model-1", prompt, "{}", "")


class _Tenant:
    """A mock client for one tenant database holding one batch of ``pages``."""

    def __init__(self, database: str, batch_id: UUID, pages: int, fetched: list):
        self.database = database
        self.batch_id = batch_id
        self.client = MagicMock(name=database)
        self.client.database = database
        # One-row pages. Like the real fetch, each returns the next row too
        # while one remains, so the batch completes in the turn of its last page.
        self.client.batch_page_size = 1
        self.client.deadline_grace_seconds = 120
        self.client.get_pending_batches.return_value = _pending(batch_id)
        remaining = [_row(batch_id, n) for n in range(pages)]

        def get_batch_rows(batch_id: UUID) -> list[LLMInput]:
            fetched.append((database, batch_id))
            rows = remaining[:2]
            del remaining[:1]
            return rows

        self.client.get_batch_rows.side_effect = get_batch_rows
        self.client.get_batch_counts.return_value = (pages, pages, 0)
        self.client.fail_remaining_rows.return_value = 0


def _completing_executor() -> MagicMock:
    executor = MagicMock()
    executor.model_paused.return_value = False
    executor.process_batch_iter.side_effect = lambda rows, database=None: iter(
        [LLMResult(r.batch_id, r.row_id, "{}", "complete", "") for r in rows]
    )
    return executor


def _service(
    discovered: list[list[str] | Exception],
    connect: Callable[[str], MagicMock],
    executor: MagicMock | BatchExecutor,
    *,
    passes: int,
) -> tuple[LLMWorkerService, threading.Event]:
    """A service whose discovery returns each of ``discovered`` in turn and
    which stops after ``passes`` passes."""
    stop_event = threading.Event()
    discovery = MagicMock()
    answers: Iterator[list[str] | Exception] = iter(discovered)
    calls = {"n": 0}

    def databases_with_table(_table: str) -> list[str]:
        calls["n"] += 1
        if calls["n"] > passes:
            stop_event.set()
        answer = next(answers, discovered[-1])
        if isinstance(answer, Exception):
            raise answer
        return answer

    discovery.databases_with_table.side_effect = databases_with_table
    service = LLMWorkerService(
        TenantRegistry(discovery, connect),
        executor,
        0.01,
        worker_info=WORKER_INFO,
        stop_event=stop_event,
    )
    return service, stop_event


class TestRotation:
    def test_tenants_take_turns_one_page_at_a_time(self):
        fetched: list = []
        tenants = {
            TENANT_A: _Tenant(TENANT_A, BATCH_A, 2, fetched),
            TENANT_B: _Tenant(TENANT_B, BATCH_B, 2, fetched),
        }
        service, _ = _service(
            [[TENANT_A, TENANT_B]],
            lambda d: tenants[d].client,
            _completing_executor(),
            passes=3,
        )

        service.run()

        assert [d for d, _ in fetched] == [
            TENANT_A, TENANT_B, TENANT_A, TENANT_B, TENANT_A, TENANT_B,
        ]

    def test_a_backlog_in_one_tenant_does_not_hold_back_new_work_in_another(self):
        fetched: list = []
        tenants = {
            TENANT_A: _Tenant(TENANT_A, BATCH_A, 5, fetched),
            TENANT_B: _Tenant(TENANT_B, BATCH_B, 1, fetched),
        }
        b_pending = []
        tenants[TENANT_B].client.get_pending_batches.side_effect = lambda: list(b_pending)
        a_rows = tenants[TENANT_A].client.get_batch_rows.side_effect

        def a_get_batch_rows(batch_id):
            b_pending[:] = _pending(BATCH_B)  # B's batch arrives during A's work
            return a_rows(batch_id)

        tenants[TENANT_A].client.get_batch_rows.side_effect = a_get_batch_rows
        service, _ = _service(
            [[TENANT_A, TENANT_B]],
            lambda d: tenants[d].client,
            _completing_executor(),
            passes=6,
        )

        service.run()

        a_fetches = [i for i, (d, _) in enumerate(fetched) if d == TENANT_A]
        b_first = next(i for i, (d, _) in enumerate(fetched) if d == TENANT_B)
        # B is served after A's first page, long before A's five pages are done.
        assert b_first == 1
        assert b_first < a_fetches[4]

    def test_writes_go_only_to_the_tenants_own_client(self):
        fetched: list = []
        tenants = {
            TENANT_A: _Tenant(TENANT_A, BATCH_A, 1, fetched),
            TENANT_B: _Tenant(TENANT_B, BATCH_B, 1, fetched),
        }
        # Tenant B's batch is past its deadline and grace: it is closed out.
        tenants[TENANT_B].client.get_pending_batches.return_value = [
            PendingBatch(BATCH_B, 500, True)
        ]
        service, _ = _service(
            [[TENANT_A, TENANT_B]],
            lambda d: tenants[d].client,
            _completing_executor(),
            passes=2,
        )

        service.run()

        a, b = tenants[TENANT_A].client, tenants[TENANT_B].client
        written_a = [r.batch_id for c in a.write_results.call_args_list for r in c.args[0]]
        assert written_a == [BATCH_A]
        b.write_results.assert_not_called()
        assert {c.args[0] for c in a.write_batch_status.call_args_list} == {BATCH_A}
        assert {c.args[0] for c in b.write_batch_status.call_args_list} == {BATCH_B}
        a.fail_remaining_rows.assert_not_called()
        assert b.fail_remaining_rows.call_args.args[0] == BATCH_B

    def test_a_re_added_tenant_writes_to_its_new_client(self):
        fetched: list = []
        built: dict[str, list[_Tenant]] = {TENANT_A: [], TENANT_B: []}

        def connect(database: str) -> MagicMock:
            batch_id = BATCH_A if database == TENANT_A else BATCH_B
            tenant = _Tenant(database, batch_id, 1, fetched)
            built[database].append(tenant)
            return tenant.client

        service, _ = _service(
            [[TENANT_A, TENANT_B], [TENANT_B], [TENANT_A, TENANT_B]],
            connect,
            _completing_executor(),
            passes=3,
        )

        service.run()

        first_a, second_a = built[TENANT_A]
        first_a.client.close.assert_called_once_with()
        assert second_a.client.write_results.called
        assert len(built[TENANT_B]) == 1

    def test_stop_mid_rotation_gives_no_more_turns(self):
        fetched: list = []
        tenants = {
            TENANT_A: _Tenant(TENANT_A, BATCH_A, 3, fetched),
            TENANT_B: _Tenant(TENANT_B, BATCH_B, 3, fetched),
        }
        service, stop_event = _service(
            [[TENANT_A, TENANT_B]],
            lambda d: tenants[d].client,
            _completing_executor(),
            passes=99,
        )
        tenants[TENANT_A].client.get_batch_rows.side_effect = lambda batch_id: (
            fetched.append((TENANT_A, batch_id)) or stop_event.set() or [_row(batch_id, 0)]
        )

        service.run()

        assert fetched == [(TENANT_A, BATCH_A)]


class TestFailures:
    def test_zero_tenants_idles_cleanly(self, caplog):
        caplog.set_level(logging.INFO)
        service, _ = _service([[]], lambda d: MagicMock(), MagicMock(), passes=2)

        service.run()

        summaries = [r for r in caplog.records if r.getMessage() == "tenant_pass_completed"]
        assert [r.tenants for r in summaries] == [0, 0]
        assert "no_tenants_found" in [r.getMessage() for r in caplog.records]

    def test_discovery_failure_idles_without_a_pass(self, caplog):
        caplog.set_level(logging.INFO)
        connect = MagicMock()
        service, _ = _service([_clickhouse_error(159)], connect, MagicMock(), passes=2)

        service.run()

        connect.assert_not_called()
        assert "tenant_pass_completed" not in [r.getMessage() for r in caplog.records]

    def test_authentication_failure_in_discovery_exits(self):
        service, _ = _service([_clickhouse_error(516)], MagicMock(), MagicMock(), passes=99)

        with pytest.raises(DatabaseError):
            service.run()

    def test_authentication_failure_building_a_client_exits(self):
        def connect(database: str) -> MagicMock:
            raise _clickhouse_error(516)

        service, _ = _service([[TENANT_A]], connect, MagicMock(), passes=99)

        with pytest.raises(DatabaseError):
            service.run()

    def test_authentication_failure_in_a_turn_exits(self):
        fetched: list = []
        tenant = _Tenant(TENANT_A, BATCH_A, 1, fetched)
        tenant.client.get_batch_rows.side_effect = _clickhouse_error(516)
        service, _ = _service([[TENANT_A]], lambda d: tenant.client, MagicMock(), passes=99)

        with pytest.raises(DatabaseError):
            service.run()

    def test_one_tenants_failure_does_not_stop_the_other(self, caplog):
        caplog.set_level(logging.INFO)
        fetched: list = []
        good = _Tenant(TENANT_B, BATCH_B, 1, fetched)

        def connect(database: str) -> MagicMock:
            if database == TENANT_A:
                raise _clickhouse_error(210)  # connection refused
            return good.client

        service, _ = _service(
            [[TENANT_A, TENANT_B]], connect, _completing_executor(), passes=1
        )

        service.run()

        assert good.client.write_results.called
        (error,) = [r for r in caplog.records if r.getMessage() == "tenant_error"]
        assert error.database == TENANT_A
        assert error.clickhouse_code == 210
        (summary,) = [r for r in caplog.records if r.getMessage() == "tenant_pass_completed"]
        assert (summary.tenants, summary.tenants_errored) == (2, 1)


class _FormattedLines(logging.Handler):
    """Formats each record when it is emitted, as the worker's stdout handler does."""

    def __init__(self) -> None:
        super().__init__()
        self.setFormatter(JSONFormatter())
        self.stream = io.StringIO()

    def emit(self, record: logging.LogRecord) -> None:
        self.stream.write(self.format(record) + "\n")


def test_every_batch_record_carries_its_tenants_database():
    fetched: list = []
    tenants = {
        TENANT_A: _Tenant(TENANT_A, BATCH_A, 1, fetched),
        TENANT_B: _Tenant(TENANT_B, BATCH_B, 1, fetched),
    }
    service, _ = _service(
        [[TENANT_A, TENANT_B]],
        lambda d: tenants[d].client,
        _completing_executor(),
        passes=2,
    )
    handler = _FormattedLines()
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        service.run()
    finally:
        root.removeHandler(handler)

    records = [json.loads(line) for line in handler.stream.getvalue().splitlines()]
    batch_records = [r for r in records if r["msg"].startswith("batch_")]
    assert batch_records
    for record in batch_records:
        batch = UUID(record["mcd"]["batch_id"])
        expected = TENANT_A if batch == BATCH_A else TENANT_B
        assert record["mcd"]["database"] == expected


def test_every_row_and_model_call_record_carries_its_tenants_database():
    """Records logged on the executor's pool threads carry the tenant's database."""
    fetched: list = []
    tenants = {
        TENANT_A: _Tenant(TENANT_A, BATCH_A, 0, fetched),
        TENANT_B: _Tenant(TENANT_B, BATCH_B, 0, fetched),
    }
    owner = {BATCH_A.int: TENANT_A, BATCH_B.int: TENANT_B}
    for tenant in tenants.values():
        # One page of two rows; the second row's prompt makes its model call fail.
        page = [
            _row(tenant.batch_id, 0),
            _row(tenant.batch_id, 1, prompt="please fail"),
        ]
        pages = [page]
        tenant.client.batch_page_size = 2
        tenant.client.get_batch_rows.side_effect = lambda batch_id, pages=pages: (
            pages.pop(0) if pages else []
        )
        tenant.client.get_batch_counts.return_value = (2, 2, 0)

    def converse(**kwargs):
        if "please fail" in str(kwargs):
            raise ClientError(
                {"Error": {"Code": "ValidationException", "Message": "bad input"}},
                "Converse",
            )
        return {
            "output": {"message": {"content": [{"text": "ok"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1},
            "ResponseMetadata": {"RequestId": "r"},
        }

    boto = MagicMock()
    boto.converse.side_effect = converse
    executor = BatchExecutor(
        BedrockProvider(BedrockConfig(region="us-east-1"), boto_client=boto),
        2,
        1,
        0,
        throttle_gate=ThrottleGate(0.01, 0.01),
        stop_event=threading.Event(),
        max_row_age_seconds=600,
    )
    service, _ = _service(
        [[TENANT_A, TENANT_B]], lambda d: tenants[d].client, executor, passes=3
    )
    handler = _FormattedLines()
    root = logging.getLogger()
    root.addHandler(handler)
    previous_level = root.level
    root.setLevel(logging.INFO)
    try:
        service.run()
    finally:
        root.setLevel(previous_level)
        root.removeHandler(handler)

    records = [json.loads(line) for line in handler.stream.getvalue().splitlines()]
    pool_records = [r for r in records if r["msg"].startswith(("row_", "llm_"))]
    assert {r["msg"] for r in pool_records} >= {"row_failed", "row_complete"}
    for record in pool_records:
        mcd = record["mcd"]
        batch_int = (
            UUID(mcd["batch_id"]).int
            if "batch_id" in mcd
            else UUID(mcd["row_id"]).int // 100
        )
        assert mcd["database"] == owner[batch_int], record["msg"]


def test_alternating_tenants_attribute_each_model_call_to_its_own_tenant(caplog):
    caplog.set_level(logging.INFO)
    fetched: list = []
    tenants = {
        TENANT_A: _Tenant(TENANT_A, BATCH_A, 2, fetched),
        TENANT_B: _Tenant(TENANT_B, BATCH_B, 2, fetched),
    }
    boto = MagicMock()
    boto.converse.return_value = {
        "output": {"message": {"content": [{"text": "ok"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1},
        "ResponseMetadata": {"RequestId": "r"},
    }
    executor = BatchExecutor(
        BedrockProvider(BedrockConfig(region="us-east-1"), boto_client=boto),
        2,
        1,
        0,
        throttle_gate=ThrottleGate(0.01, 0.01),
        stop_event=threading.Event(),
        max_row_age_seconds=600,
    )
    service, _ = _service(
        [[TENANT_A, TENANT_B]], lambda d: tenants[d].client, executor, passes=3
    )

    service.run()

    calls = [r for r in caplog.records if r.getMessage() == "llm_call"]
    assert len(calls) == 4
    for record in calls:
        expected = TENANT_A if UUID(record.batch_id) == BATCH_A else TENANT_B
        assert record.database == expected


class TestWorkerInfoPerTenant:
    @staticmethod
    def _tenants(fetched: list) -> dict[str, _Tenant]:
        return {
            TENANT_A: _Tenant(TENANT_A, BATCH_A, 0, fetched),
            TENANT_B: _Tenant(TENANT_B, BATCH_B, 0, fetched),
        }

    def test_each_tenant_publishes_on_its_first_pass_only(self, mocker):
        clock = mocker.patch("llm_worker.main.time.monotonic", return_value=1000.0)
        tenants = self._tenants([])
        service, _ = _service(
            [[TENANT_A], [TENANT_A, TENANT_B], [TENANT_A, TENANT_B]],
            lambda d: tenants[d].client,
            MagicMock(),
            passes=3,
        )

        service.run()

        assert clock.called
        assert tenants[TENANT_A].client.write_worker_info.call_count == 1
        assert tenants[TENANT_B].client.write_worker_info.call_count == 1

    def test_one_tenants_failed_publish_retries_without_the_other(self, mocker):
        # Each clock read is 31 s later: past the 30 s retry after a failure,
        # far short of the 10 minute republish after a success.
        ticks = iter(1000.0 + 31 * n for n in range(1000))
        mocker.patch("llm_worker.main.time.monotonic", side_effect=lambda: next(ticks))
        tenants = self._tenants([])
        tenants[TENANT_A].client.write_worker_info.side_effect = [
            _clickhouse_error(60),
            None,
        ]
        service, _ = _service(
            [[TENANT_A, TENANT_B]], lambda d: tenants[d].client, MagicMock(), passes=2
        )

        service.run()

        assert tenants[TENANT_A].client.write_worker_info.call_count == 2
        assert tenants[TENANT_B].client.write_worker_info.call_count == 1

    def test_a_re_added_tenant_publishes_again(self):
        fetched: list = []
        built: list[_Tenant] = []

        def connect(database: str) -> MagicMock:
            tenant = _Tenant(database, BATCH_A, 0, fetched)
            built.append(tenant)
            return tenant.client

        service, _ = _service(
            [[TENANT_A], [], [TENANT_A]], connect, MagicMock(), passes=3
        )

        service.run()

        assert [t.client.write_worker_info.call_count for t in built] == [1, 1]
