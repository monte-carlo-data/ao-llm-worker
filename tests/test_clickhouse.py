from uuid import UUID, uuid4

import pytest

from llm_worker.clickhouse import ClickHouseClient, LLMResult
from tests.schema_helpers import SCHEMAS

pytestmark = [pytest.mark.clickhouse]

CAPABILITIES = ("output_format", "thinking", "effort")

# Fixed UUIDs for deterministic tests.
BATCH_1 = UUID("00000000-0000-0000-0000-000000000001")
BATCH_2 = UUID("00000000-0000-0000-0000-000000000002")
BATCH_3 = UUID("00000000-0000-0000-0000-000000000003")
ROW_1 = UUID("00000000-0000-0000-0000-000000000011")
ROW_2 = UUID("00000000-0000-0000-0000-000000000012")


def _insert_input(
    ch_client, batch_id, row_id, model_id="test-model", prompt="test prompt"
):
    ch_client._client.insert(
        "llm_inputs",
        [[batch_id, row_id, model_id, prompt, "{}", ""]],
        column_names=[
            "batch_id",
            "row_id",
            "model_id",
            "prompt",
            "params",
            "tool_config",
        ],
    )


def _insert_result(ch_client, batch_id, row_id, status="complete"):
    ch_client._client.insert(
        "llm_results",
        [[batch_id, row_id, '{"output_text": "done"}', status, ""]],
        column_names=["batch_id", "row_id", "response", "status", "error"],
    )


def _insert_pending_batch(ch_client, batch_id):
    ch_client.write_batch_status(batch_id, "pending")


class TestWriteWorkerInfo:
    def test_writes_row(self, ch_client):
        ch_client.write_worker_info("aws", "bedrock", CAPABILITIES)
        result = ch_client._client.query(
            "SELECT cloud, provider, capabilities FROM llm_worker_info FINAL"
            " ORDER BY updated_at DESC LIMIT 1"
        )
        assert result.result_rows[0] == ("aws", "bedrock", list(CAPABILITIES))

    def test_writes_without_capabilities_on_an_older_table(self, ch_client):
        ch_client._client.command(
            "ALTER TABLE llm_worker_info DROP COLUMN capabilities"
        )
        try:
            ch_client.write_worker_info("gcp", "vertex", CAPABILITIES)
            result = ch_client._client.query(
                "SELECT cloud, provider FROM llm_worker_info FINAL"
            )
            assert result.result_rows == [("gcp", "vertex")]
        finally:
            ch_client._client.command(
                "ALTER TABLE llm_worker_info ADD COLUMN IF NOT EXISTS"
                " capabilities Array(LowCardinality(String)) DEFAULT []"
            )

    def test_republish_keeps_single_row(self, ch_client):
        ch_client.write_worker_info("gcp", "vertex", CAPABILITIES)
        ch_client.write_worker_info("gcp", "vertex", CAPABILITIES)
        result = ch_client._client.query("SELECT count() FROM llm_worker_info FINAL")
        assert result.result_rows[0][0] == 1


def _pending_ids(ch_client) -> list[UUID]:
    return [p.batch_id for p in ch_client.get_pending_batches()]


def _insert_pending_at(ch_client, batch_id, seconds_ago, max_wait_seconds=None):
    """Insert a pending row created ``seconds_ago`` on ClickHouse's clock."""
    columns = "batch_id, status, created_at"
    values = f"'{batch_id}', 'pending', now() - {seconds_ago}"
    if max_wait_seconds is not None:
        columns += ", max_wait_seconds"
        values += f", {max_wait_seconds}"
    ch_client._client.command(f"INSERT INTO llm_batches ({columns}) VALUES ({values})")


def _has_wait_column(ch_client) -> bool:
    return ch_client._has_column("llm_batches", "max_wait_seconds")


def _schema_has_wait_column(request) -> bool:
    return SCHEMAS[request.node.callspec.params["ch_client"]]


@pytest.fixture
def wait_column(request, ch_client):
    """Run only on the schema with llm_batches.max_wait_seconds.

    Skips on the schema meant to lack the column, and fails on the one meant to
    have it, so a schema that loses the column can't skip these tests silently.
    """
    if not _schema_has_wait_column(request):
        pytest.skip("needs the max_wait_seconds column")
    assert _has_wait_column(ch_client), "the schema is missing max_wait_seconds"


@pytest.fixture
def no_wait_column(request, ch_client):
    """Run only on the schema without llm_batches.max_wait_seconds.

    Fails, rather than skips, if that schema gains the column.
    """
    if _schema_has_wait_column(request):
        pytest.skip("needs a schema without max_wait_seconds")
    assert not _has_wait_column(ch_client), "the schema has max_wait_seconds"


class TestGetPendingBatches:
    def test_no_pending_batches(self, ch_client):
        assert ch_client.get_pending_batches() == []

    def test_one_pending_batch(self, ch_client):
        _insert_pending_batch(ch_client, BATCH_1)
        assert _pending_ids(ch_client) == [BATCH_1]

    def test_multiple_pending_batches(self, ch_client):
        _insert_pending_batch(ch_client, BATCH_1)
        _insert_pending_batch(ch_client, BATCH_2)
        assert sorted(_pending_ids(ch_client)) == sorted([BATCH_1, BATCH_2])

    def test_completed_batch_not_returned(self, ch_client):
        _insert_pending_batch(ch_client, BATCH_1)
        ch_client.write_batch_status(BATCH_1, "complete", completed_rows=1)
        assert ch_client.get_pending_batches() == []

    def test_batch_without_pending_status_not_returned(self, ch_client):
        _insert_input(ch_client, BATCH_1, ROW_1)
        assert ch_client.get_pending_batches() == []


class TestPendingBatchDeadlines:
    def test_a_younger_batch_due_sooner_comes_first(self, ch_client, wait_column):
        # The only case where earliest deadline first differs from oldest first
        # or batch id order: the younger batch, with the later id, is due sooner.
        long, short = BATCH_1, BATCH_2
        _insert_pending_at(ch_client, long, 300, max_wait_seconds=850)  # due in 550 s
        _insert_pending_at(ch_client, short, 50, max_wait_seconds=240)  # due in 190 s

        pending = ch_client.get_pending_batches()

        assert [p.batch_id for p in pending] == [short, long]
        assert [p.deadline_recorded for p in pending] == [True, True]
        assert not any(p.past_deadline for p in pending)

    def test_close_outs_then_meetable_batches_then_the_grace_window(
        self, ch_client, wait_column
    ):
        # Ids in neither ascending nor descending order, so id order can't pass.
        in_grace, meetable, overdue = BATCH_2, BATCH_1, BATCH_3
        _insert_pending_at(ch_client, in_grace, 900, max_wait_seconds=850)  # 50 s past
        _insert_pending_at(ch_client, meetable, 100, max_wait_seconds=850)  # due in 750 s
        _insert_pending_at(ch_client, overdue, 1100, max_wait_seconds=850)  # 250 s past

        assert _pending_ids(ch_client) == [overdue, meetable, in_grace]

    def test_the_grace_window_is_least_overdue_first(self, ch_client, wait_column):
        # Each its own wait, so creation order differs from deadline order. Id,
        # oldest-first, newest-first and shortest-wait-first orders all differ.
        _insert_pending_at(ch_client, BATCH_2, 855, max_wait_seconds=850)  # 5 s past
        _insert_pending_at(ch_client, BATCH_3, 300, max_wait_seconds=240)  # 60 s past
        _insert_pending_at(ch_client, BATCH_1, 355, max_wait_seconds=240)  # 115 s past

        assert _pending_ids(ch_client) == [BATCH_2, BATCH_3, BATCH_1]

    def test_the_configured_grace_decides_the_close_outs(self, ch_client, wait_column):
        short_grace = ClickHouseClient(
            client=ch_client._client, deadline_grace_seconds=30
        )
        _insert_pending_at(ch_client, BATCH_1, 100, max_wait_seconds=850)  # due in 750 s
        _insert_pending_at(ch_client, BATCH_2, 290, max_wait_seconds=240)  # 50 s past

        # Past a 30 s grace, the batch sorts first as a close-out; inside the
        # default grace it would sort last.
        assert _pending_ids(short_grace) == [BATCH_2, BATCH_1]
        assert _pending_ids(ch_client) == [BATCH_1, BATCH_2]

    def test_past_deadline_on_clickhouse_clock(self, ch_client, wait_column):
        _insert_pending_at(ch_client, BATCH_1, 300, max_wait_seconds=240)

        (pending,) = ch_client.get_pending_batches()

        assert pending.past_deadline
        assert 59 <= pending.seconds_past_deadline <= 65

    def test_missing_wait_falls_back_to_the_default(self, ch_client):
        _insert_pending_at(ch_client, BATCH_1, 100)

        (pending,) = ch_client.get_pending_batches()

        assert pending.deadline_recorded is False
        assert -755 <= pending.seconds_past_deadline <= -745

    def test_schema_without_the_column_uses_the_default(self, ch_client, no_wait_column):
        _insert_pending_at(ch_client, BATCH_1, 900)  # 50 s past, inside the grace
        _insert_pending_at(ch_client, BATCH_2, 100)

        pending = ch_client.get_pending_batches()

        assert [p.batch_id for p in pending] == [BATCH_2, BATCH_1]
        assert pending[1].past_deadline
        assert not any(p.deadline_recorded for p in pending)

    def test_completed_batch_is_excluded(self, ch_client, wait_column):
        _insert_pending_at(ch_client, BATCH_1, 300, max_wait_seconds=240)
        ch_client.write_batch_status(BATCH_1, "complete")

        assert ch_client.get_pending_batches() == []


class TestGetBatchRows:
    def test_reports_row_age_from_created_at(self, ch_client):
        _insert_input(ch_client, BATCH_1, ROW_1)
        ch_client._client.command(
            """INSERT INTO llm_inputs
                (batch_id, row_id, model_id, prompt, params, tool_config, created_at)
            SELECT {batch_id:UUID}, {row_id:UUID}, 'test-model', 'p', '{}', '',
                now() - toIntervalMinute(20)""",
            parameters={"batch_id": BATCH_1, "row_id": ROW_2},
        )

        ages = {r.row_id: r.age_seconds for r in ch_client.get_batch_rows(BATCH_1)}

        assert 0 <= ages[ROW_1] < 60
        assert 1200 <= ages[ROW_2] < 1260

    def test_returns_a_page_and_one_row_past_it(self, ch_client):
        small_pages = ClickHouseClient(client=ch_client._client, batch_page_size=2)
        rows = [UUID(int=0x11 + n) for n in range(4)]
        for row_id in rows:
            _insert_input(ch_client, BATCH_1, row_id)

        fetched = [r.row_id for r in small_pages.get_batch_rows(BATCH_1)]

        assert fetched == rows[:3]

    def test_returns_all_rows(self, ch_client):
        _insert_input(ch_client, BATCH_1, ROW_1, "model-a", "prompt 1")
        _insert_input(ch_client, BATCH_1, ROW_2, "model-a", "prompt 2")
        rows = ch_client.get_batch_rows(BATCH_1)
        assert len(rows) == 2
        assert {r.row_id for r in rows} == {ROW_1, ROW_2}

    def test_skips_already_processed_rows(self, ch_client):
        _insert_input(ch_client, BATCH_1, ROW_1)
        _insert_input(ch_client, BATCH_1, ROW_2)
        _insert_result(ch_client, BATCH_1, ROW_1)
        rows = ch_client.get_batch_rows(BATCH_1)
        assert len(rows) == 1
        assert rows[0].row_id == ROW_2

    def test_does_not_return_other_batches(self, ch_client):
        _insert_input(ch_client, BATCH_1, ROW_1)
        _insert_input(ch_client, BATCH_2, ROW_1)
        rows = ch_client.get_batch_rows(BATCH_1)
        assert len(rows) == 1
        assert rows[0].batch_id == BATCH_1

    def test_returns_all_fields(self, ch_client):
        b1 = uuid4()
        r1 = uuid4()
        ch_client._client.insert(
            "llm_inputs",
            [
                [
                    b1,
                    r1,
                    "claude-3",
                    "analyze this",
                    '{"maxTokens": 100}',
                    '{"tools": []}',
                ]
            ],
            column_names=[
                "batch_id",
                "row_id",
                "model_id",
                "prompt",
                "params",
                "tool_config",
            ],
        )
        rows = ch_client.get_batch_rows(b1)
        assert len(rows) == 1
        row = rows[0]
        assert row.batch_id == b1
        assert row.row_id == r1
        assert row.model_id == "claude-3"
        assert row.prompt == "analyze this"
        assert row.params == '{"maxTokens": 100}'
        assert row.tool_config == '{"tools": []}'

    def test_empty_batch(self, ch_client):
        rows = ch_client.get_batch_rows(uuid4())
        assert rows == []


class TestWriteResults:
    def test_write_single_result(self, ch_client):
        b1 = uuid4()
        r1 = uuid4()
        results = [
            LLMResult(
                batch_id=b1,
                row_id=r1,
                response='{"output_text": "hello"}',
                status="complete",
                error="",
            )
        ]
        ch_client.write_results(results)
        rows = ch_client._client.query("SELECT * FROM llm_results").result_rows
        assert len(rows) == 1
        assert rows[0][0] == b1
        assert rows[0][1] == r1
        assert rows[0][3] == "complete"

    def test_write_multiple_results(self, ch_client):
        b1 = uuid4()
        r1 = uuid4()
        r2 = uuid4()
        results = [
            LLMResult(b1, r1, '{"output_text": "a"}', "complete", ""),
            LLMResult(b1, r2, "", "failed", "model error"),
        ]
        ch_client.write_results(results)
        rows = ch_client._client.query(
            "SELECT * FROM llm_results ORDER BY row_id"
        ).result_rows
        assert len(rows) == 2
        statuses = {r[3] for r in rows}
        assert statuses == {"complete", "failed"}
        failed_row = next(r for r in rows if r[3] == "failed")
        assert failed_row[4] == "model error"

    def test_write_empty_list(self, ch_client):
        ch_client.write_results([])
        rows = ch_client._client.query("SELECT * FROM llm_results").result_rows
        assert len(rows) == 0

    def test_write_results_waits_for_async_visibility(self, mocker):
        mock_client = mocker.Mock()
        ch = ClickHouseClient(client=mock_client)
        result = LLMResult(uuid4(), uuid4(), '{"output_text": "hello"}', "complete", "")

        ch.write_results([result])

        assert mock_client.insert.call_count == 1
        assert mock_client.insert.call_args.kwargs["settings"] == {
            "async_insert": 1,
            "wait_for_async_insert": 1,
        }


class TestBatchCounts:
    def test_get_batch_counts(self, ch_client):
        _insert_input(ch_client, BATCH_1, ROW_1)
        _insert_input(ch_client, BATCH_1, ROW_2)
        _insert_input(ch_client, BATCH_1, uuid4())
        _insert_result(ch_client, BATCH_1, ROW_1, status="complete")
        _insert_result(ch_client, BATCH_1, ROW_2, status="failed")

        total_rows, completed_rows, failed_rows = ch_client.get_batch_counts(BATCH_1)

        assert total_rows == 3
        assert completed_rows == 1
        assert failed_rows == 1


class TestWriteBatchStatus:
    def test_write_pending_status(self, ch_client):
        ch_client.write_batch_status(BATCH_1, "pending", total_rows=5)
        rows = ch_client._client.query(
            """SELECT
                batch_id,
                status,
                total_rows,
                completed_rows,
                failed_rows
            FROM llm_batches"""
        ).result_rows
        assert len(rows) == 1
        assert rows[0][0] == BATCH_1
        assert rows[0][1] == "pending"
        assert rows[0][2] == 5
        assert rows[0][3] == 0
        assert rows[0][4] == 0

    def test_write_complete_status(self, ch_client):
        ch_client.write_batch_status(
            BATCH_1, "complete", total_rows=10, completed_rows=8, failed_rows=2
        )
        rows = ch_client._client.query(
            """SELECT
                batch_id,
                status,
                total_rows,
                completed_rows,
                failed_rows
            FROM llm_batches"""
        ).result_rows
        assert len(rows) == 1
        assert rows[0][1] == "complete"
        assert rows[0][2] == 10
        assert rows[0][3] == 8
        assert rows[0][4] == 2

    def test_append_only_multiple_events(self, ch_client):
        ch_client.write_batch_status(BATCH_1, "pending")
        ch_client.write_batch_status(BATCH_1, "complete", completed_rows=5)
        rows = ch_client._client.query(
            "SELECT status FROM llm_batches WHERE batch_id = {batch_id:UUID}",
            parameters={"batch_id": BATCH_1},
        ).result_rows
        assert len(rows) == 2
        statuses = {r[0] for r in rows}
        assert statuses == {"pending", "complete"}
