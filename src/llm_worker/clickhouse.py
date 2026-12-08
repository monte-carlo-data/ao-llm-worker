"""ClickHouse client for llm_inputs and llm_results tables."""

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

import clickhouse_connect
from clickhouse_connect.driver.client import Client

from llm_worker.config import DEFAULT_DEADLINE_GRACE_SECONDS, ClickHouseConfig

logger = logging.getLogger(__name__)

# The deadline for a batch whose writer recorded no wait: the longest wait any
# reader uses.
DEFAULT_MAX_WAIT_SECONDS = 850


@dataclass
class LLMInput:
    batch_id: UUID
    row_id: UUID
    model_id: str
    prompt: str
    params: str
    tool_config: str
    # Seconds since the row was inserted, measured by ClickHouse when the row is
    # fetched, so the worker never compares its own clock with created_at.
    age_seconds: int = 0


@dataclass(frozen=True)
class PendingBatch:
    """A pending batch and where it stands against its reader's deadline.

    The deadline is the batch's ``created_at`` plus its ``max_wait_seconds``, or
    plus ``DEFAULT_MAX_WAIT_SECONDS`` when it has none. Both are measured on
    ClickHouse's clock.
    """

    batch_id: UUID
    # Seconds since the deadline; negative before it.
    seconds_past_deadline: int
    # Whether the deadline came from the batch's own max_wait_seconds.
    deadline_recorded: bool

    @property
    def past_deadline(self) -> bool:
        return self.seconds_past_deadline > 0


@dataclass
class LLMResult:
    batch_id: UUID
    row_id: UUID
    response: str
    status: str
    error: str


# Ports that only take TLS. The client library infers TLS from them too, but its
# documented contract is that an explicit ``secure`` overrides the port, so the
# worker says so itself.
_TLS_PORTS = frozenset({443, 8443})


def _ca_cert(path: str) -> str | None:
    """The CA bundle to verify the server with, or None for the system trust store.

    An empty file counts as unset: some issuers publish an empty ``ca.crt``, and
    loading it would fail every connection.
    """
    if not path:
        return None
    if os.path.getsize(path) == 0:
        logger.warning("ch_ca_cert_empty")
        return None
    return path


class ClickHouseClient:
    """One connection to ClickHouse, bound to a tenant database.

    Built with no ``database`` it uses the user's default database, for
    discovering the databases the worker can serve.
    """

    def __init__(
        self,
        config: ClickHouseConfig | None = None,
        database: str | None = None,
        *,
        client: Client | None = None,
        pending_batch_limit: int = 100,
        batch_page_size: int = 100,
        deadline_grace_seconds: int = DEFAULT_DEADLINE_GRACE_SECONDS,
    ):
        self._pending_batch_limit = pending_batch_limit
        self._batch_page_size = batch_page_size
        self._deadline_grace_seconds = deadline_grace_seconds
        self._warned_no_capabilities_column = False
        # (table, column) -> exists; cleared in write_worker_info.
        self._columns: dict[tuple[str, str], bool] = {}
        if client:
            self._client = client
        elif config:
            # Without a database, the connection uses the user's default, which
            # discovery doesn't depend on.
            bound: dict[str, Any] = {"database": database} if database else {}
            self._client = clickhouse_connect.get_client(
                host=config.host,
                port=config.port,
                username=config.user,
                password=config.password,
                secure=bool(config.ca_cert) or config.port in _TLS_PORTS,
                verify=True,
                ca_cert=_ca_cert(config.ca_cert),
                **bound,
            )
        else:
            raise ValueError("Either config or client must be provided")

    @property
    def database(self) -> str | None:
        """The database this client reads and writes."""
        return self._client.database

    @property
    def batch_page_size(self) -> int:
        """The most rows in a page of a batch."""
        return self._batch_page_size

    @property
    def deadline_grace_seconds(self) -> int:
        """Seconds past its deadline before a batch is closed out."""
        return self._deadline_grace_seconds

    def close(self) -> None:
        self._client.close()

    def databases_with_table(self, table: str) -> list[str]:
        """The databases holding ``table`` that this user can see."""
        result = self._client.query(
            """
            SELECT DISTINCT database
            FROM system.tables
            WHERE name = {table:String}
            ORDER BY database
        """,
            parameters={"table": table},
        )
        return [row[0] for row in result.result_rows]

    def show_databases(self) -> list[str]:
        return [row[0] for row in self._client.query("SHOW DATABASES").result_rows]

    def table_exists(self, database: str, table: str) -> bool:
        """Whether ``database.table`` exists. Raises access-denied (497) when the
        user has no grant on it."""
        result = self._client.query(
            "EXISTS TABLE {database:Identifier}.{table:Identifier}",
            parameters={"database": database, "table": table},
        )
        return bool(result.result_rows[0][0])

    def write_worker_info(
        self, cloud: str, provider: str, capabilities: Sequence[str]
    ) -> None:
        """Publish this worker's cloud, provider and capabilities.

        The monolith reads the cloud to pick the deployment's cloud-native model
        pool, and the capabilities to decide which models it can offer. The table
        defaults updated_at to now(); a ReplacingMergeTree keyed on (cloud, provider)
        keeps a single current row, so re-publishing is cheap and idempotent.

        On an older chart without the ``capabilities`` column, only the cloud and
        provider are written. The worker republishes periodically, so the
        capabilities land once the chart's migration adds the column.

        Each write sends a new deduplication token. A replicated table drops an insert
        block it has already accepted, and this block repeats on every republish, so
        without the token a republish couldn't replace a newer row written by
        something else, such as an older chart's schema job.
        """
        # The worker info is republished on a schedule, and that schedule also
        # refreshes the column checks, so a column added by a schema migration
        # is picked up without a restart.
        self._columns.clear()
        settings = {"async_insert": 0, "insert_deduplication_token": str(uuid4())}
        if self._has_column("llm_worker_info", "capabilities"):
            self._client.insert(
                "llm_worker_info",
                [[cloud, provider, list(capabilities)]],
                column_names=["cloud", "provider", "capabilities"],
                settings=settings,
            )
            logger.info(
                "worker_info_written",
                extra={
                    "cloud": cloud,
                    "provider": provider,
                    "capabilities": list(capabilities),
                },
            )
            return
        self._client.insert(
            "llm_worker_info",
            [[cloud, provider]],
            column_names=["cloud", "provider"],
            settings=settings,
        )
        extra = {"cloud": cloud, "provider": provider}
        if self._warned_no_capabilities_column:
            logger.debug("worker_info_written_without_capabilities", extra=extra)
        else:
            self._warned_no_capabilities_column = True
            logger.warning("worker_info_written_without_capabilities", extra=extra)

    def _has_column(self, table: str, column: str) -> bool:
        """Whether ``table`` in this client's database has ``column``.

        Checked up front, not by parsing an error: the chart's schema Job and the
        worker roll out together, so a new column can still be missing.
        """
        key = (table, column)
        if key not in self._columns:
            result = self._client.query(
                """
                SELECT count()
                FROM system.columns
                WHERE database = currentDatabase()
                  AND table = {table:String}
                  AND name = {column:String}
            """,
                parameters={"table": table, "column": column},
            )
            self._columns[key] = result.result_rows[0][0] > 0
        return self._columns[key]

    def get_pending_batches(self) -> list[PendingBatch]:
        """Pending batches in the order to work them.

        First the batches more than the grace past their deadline, which are
        closed out without a model call. Then the batches that can still meet
        their deadline, earliest deadline first. Last the batches inside the
        grace, least overdue first, whose readers may still be polling.
        """
        if self._has_column("llm_batches", "max_wait_seconds"):
            recorded_wait = "anyIf(max_wait_seconds, status = 'pending')"
        else:
            recorded_wait = "CAST(NULL, 'Nullable(UInt32)')"
        result = self._client.query(
            """
            SELECT
                batch_id,
                dateDiff('second', anyIf(created_at, status = 'pending'), now())
                    - coalesce("""
            + recorded_wait
            + """, {default_max_wait:UInt32}) AS seconds_past_deadline,
                """
            + recorded_wait
            + """ IS NOT NULL AS deadline_recorded
            FROM llm_batches
            GROUP BY batch_id
            HAVING
                countIf(status = 'pending') > 0
                AND countIf(status = 'complete') = 0
            ORDER BY
                multiIf(
                    seconds_past_deadline > {grace:Int32}, 0,
                    seconds_past_deadline <= 0, 1,
                    2
                ),
                abs(seconds_past_deadline),
                batch_id
            LIMIT {pending_batch_limit:UInt32}
        """,
            parameters={
                "default_max_wait": DEFAULT_MAX_WAIT_SECONDS,
                "grace": self._deadline_grace_seconds,
                "pending_batch_limit": self._pending_batch_limit,
            },
        )
        return [
            PendingBatch(
                batch_id=row[0],
                seconds_past_deadline=int(row[1]),
                deadline_recorded=bool(row[2]),
            )
            for row in result.result_rows
        ]

    def get_batch_rows(self, batch_id: UUID) -> list[LLMInput]:
        """The batch's rows without a result, in row order: a page, plus one more
        row when the batch has rows past the page."""
        result = self._client.query(
            """
            SELECT
                batch_id,
                row_id,
                model_id,
                prompt,
                params,
                tool_config,
                dateDiff('second', created_at, now()) AS age_seconds
            FROM llm_inputs
            WHERE batch_id = {batch_id:UUID}
              AND row_id NOT IN (
                  SELECT row_id
                  FROM llm_results
                  WHERE batch_id = {batch_id:UUID}
              )
            ORDER BY row_id
            LIMIT {page_size:UInt32}
        """,
            parameters={"batch_id": batch_id, "page_size": self._batch_page_size + 1},
        )
        return [
            LLMInput(
                batch_id=row[0],
                row_id=row[1],
                model_id=row[2],
                prompt=row[3],
                params=row[4],
                tool_config=row[5],
                age_seconds=row[6],
            )
            for row in result.result_rows
        ]

    def write_results(self, results: list[LLMResult]) -> None:
        if not results:
            return
        data = [[r.batch_id, r.row_id, r.response, r.status, r.error] for r in results]
        self._client.insert(
            "llm_results",
            data,
            column_names=["batch_id", "row_id", "response", "status", "error"],
            settings={"async_insert": 1, "wait_for_async_insert": 1},
        )
        logger.info("results_written", extra={"count": len(results)})

    def fail_remaining_rows(self, batch_id: UUID, error: str) -> int:
        """Write a failed result with ``error`` for every row of the batch that
        has none, in one statement, and return how many were written. Running it
        again writes nothing."""
        summary = self._client.command(
            """
            INSERT INTO llm_results (batch_id, row_id, response, status, error)
            SELECT batch_id, row_id, '', 'failed', {error:String}
            FROM llm_inputs
            WHERE batch_id = {batch_id:UUID}
              AND row_id NOT IN (
                  SELECT row_id
                  FROM llm_results
                  WHERE batch_id = {batch_id:UUID}
              )
        """,
            parameters={"batch_id": batch_id, "error": error},
            settings={"async_insert": 0},
        )
        return int(getattr(summary, "written_rows", 0))

    def get_batch_counts(self, batch_id: UUID) -> tuple[int, int, int]:
        result = self._client.query(
            """
            SELECT
                (SELECT count()
                 FROM llm_inputs
                 WHERE batch_id = {batch_id:UUID}) AS total_rows,
                countIf(status = 'complete') AS completed_rows,
                countIf(status = 'failed') AS failed_rows
            FROM llm_results
            WHERE batch_id = {batch_id:UUID}
        """,
            parameters={"batch_id": batch_id},
        )
        row = result.result_rows[0]
        return row[0], row[1], row[2]

    def write_batch_status(
        self,
        batch_id: UUID,
        status: str,
        total_rows: int = 0,
        completed_rows: int = 0,
        failed_rows: int = 0,
    ) -> None:
        self._client.insert(
            "llm_batches",
            [[batch_id, status, total_rows, completed_rows, failed_rows]],
            column_names=[
                "batch_id",
                "status",
                "total_rows",
                "completed_rows",
                "failed_rows",
            ],
            settings={"async_insert": 0},
        )
