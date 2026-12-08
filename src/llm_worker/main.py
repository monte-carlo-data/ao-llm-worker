"""Entry point and polling loop."""

import logging
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from enum import Enum
from types import FrameType
from uuid import UUID

from clickhouse_connect.driver.exceptions import ClickHouseError
from tenacity import (
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from llm_worker.clickhouse import ClickHouseClient, LLMResult, PendingBatch
from llm_worker.config import ServiceConfig, load_config
from llm_worker.errors import error_fields, is_fatal, is_transient
from llm_worker.executor import BatchExecutor, Deferred, FlushPoint, StreamItem
from llm_worker.providers import create_provider, load_provider_config
from llm_worker.logging_setup import configure_logging, database_log_context
from llm_worker.tenants import TenantRegistry
from llm_worker.throttle import ThrottleGate

configure_logging()
logger = logging.getLogger(__name__)

RESULT_WRITE_BATCH_SIZE = 50
RESULT_WRITE_MAX_ATTEMPTS = 3
BATCH_STATUS_WRITE_MAX_ATTEMPTS = 3
# How often the worker republishes its cloud, provider and capabilities. The chart's
# schema Job and the worker roll out together, so the capabilities column can appear
# after startup; republishing picks it up without a restart.
WORKER_INFO_REPUBLISH_SECONDS = 600
# A failed write, such as at startup before ClickHouse is reachable, retries sooner.
WORKER_INFO_RETRY_SECONDS = 30
# The result error for a row whose batch passed its deadline before the row ran.
DEADLINE_PASSED_ERROR = "deadline passed before the row was evaluated"
# Consecutive failed turns, not counting transient errors, after which a batch is
# set aside. A set-aside batch is skipped until it is due to be closed out. Then
# it is tried again once CLOSE_OUT_RETRY_SECONDS have passed since it was set
# aside or since its last failed close-out.
QUARANTINE_AFTER_FAILURES = 3
# How long a set-aside batch waits between close-out attempts.
CLOSE_OUT_RETRY_SECONDS = 300
# A batch is closed out within minutes of its deadline, so per-batch state this
# old belongs to a batch something else completed.
BATCH_STATE_RETENTION_SECONDS = 24 * 60 * 60


class TurnStatus(Enum):
    """How a turn on a batch ended."""

    # Every row has a result and the batch is marked complete.
    COMPLETED = "completed"
    # A page's results are written and the batch may have more rows.
    PAGE_WRITTEN = "page_written"
    # Some rows were deferred because the backend throttled them or their model is
    # paused; the batch stays pending for a later turn.
    DEFERRED = "deferred"
    # The worker is stopping; the batch stays pending for the next worker.
    INTERRUPTED = "interrupted"


@dataclass(frozen=True)
class BatchTurn:
    """What one turn on a batch did, for the caller's scheduling.

    ``deferred_rows`` counts rows left without a result in this turn (throttled,
    their model paused, or the worker stopped); the batch stays pending and a
    later turn retries them. ``results_written`` counts the results this turn wrote.
    """

    status: TurnStatus
    deferred_rows: int = 0
    results_written: int = 0

    @property
    def wrote(self) -> bool:
        """Whether the turn changed the batch: wrote results or completed it."""
        return self.results_written > 0 or self.status is TurnStatus.COMPLETED


@dataclass(frozen=True)
class TenantTurn:
    """What one tenant's turn in a pass did."""

    # Results were written or a batch was completed.
    wrote: bool = False
    # Batches completed or closed out.
    completed: int = 0
    # Rows were left for a paused or throttled model: a page deferred them, or
    # a batch was skipped while its models are paused.
    deferred: bool = False
    # A batch's turn raised.
    errored: bool = False


@dataclass(frozen=True)
class WorkerInfo:
    """What the worker publishes to llm_worker_info."""

    cloud: str
    provider: str
    capabilities: tuple[str, ...]


class TenantWorker:
    """Processes one tenant database's batches."""

    def __init__(
        self,
        ch: ClickHouseClient,
        executor: BatchExecutor,
        poll_interval: float,
        *,
        worker_info: WorkerInfo,
        stop_event: threading.Event,
    ):
        self._ch = ch
        self._executor = executor
        self._poll_interval = poll_interval
        # Set on SIGTERM/SIGINT or LLMWorkerService.stop(). An Event rather than
        # a bool so the executor's threads can share it and stop promptly.
        self._stop_event = stop_event
        self._worker_info = worker_info
        self._worker_info_next_at: float | None = None
        # Per-batch state. Each entry carries when it was recorded (monotonic
        # seconds), for _forget_old_batch_state.
        # Batches this worker has fetched rows for and not yet completed.
        self._started_batches: dict[UUID, float] = {}
        # Consecutive failed turns, not counting transient errors.
        self._failures: dict[UUID, tuple[int, float]] = {}
        # Batches set aside; see QUARANTINE_AFTER_FAILURES.
        self._quarantined: dict[UUID, float] = {}
        # The models of the batch's last deferring page. While all of them are
        # paused, the batch is skipped without fetching its rows.
        self._batch_models: dict[UUID, tuple[frozenset[str], float]] = {}

    @property
    def _should_stop(self) -> bool:
        return self._stop_event.is_set()

    def take_tenant_turn(self) -> TenantTurn:
        """Give this tenant one turn: close out every batch past its deadline
        and grace, then take a page of its most urgent batch that can make
        progress.

        The pending batches are fetched fresh, so their deadlines are current. A
        batch whose models are all paused, or whose page deferred every row, is
        passed over for the next. An error taking a page ends the turn; a failed
        close-out doesn't. Each error counts against its batch (see
        QUARANTINE_AFTER_FAILURES).

        Raises:
            Exception: An error that should stop the worker (see
                ``errors.is_fatal``), or one fetching the pending batches.
        """
        self._maybe_publish_worker_info()
        self._forget_old_batch_state()
        wrote = deferred = errored = False
        completed = 0
        for batch in self._ch.get_pending_batches():
            if self._should_stop:
                break
            if self._set_aside(batch):
                continue
            closing_out = self._due_for_close_out(batch)
            if not closing_out and self._models_paused(batch.batch_id):
                deferred = True
                continue
            try:
                turn = self.take_turn(batch)
            except Exception as exc:
                if is_fatal(exc):
                    raise
                self._record_failure(batch.batch_id, exc)
                errored = True
                # A close-out makes no model call, so it doesn't use up the turn.
                if closing_out:
                    continue
                return TenantTurn(
                    wrote=wrote, completed=completed, deferred=deferred, errored=True
                )
            self._failures.pop(batch.batch_id, None)
            wrote = wrote or turn.wrote
            completed += turn.status is TurnStatus.COMPLETED
            # A close-out makes no model call, so it doesn't use up the turn.
            if closing_out:
                continue
            if turn.status is TurnStatus.DEFERRED and not turn.wrote:
                deferred = True
                continue
            return TenantTurn(
                wrote=wrote,
                completed=completed,
                deferred=deferred or turn.status is TurnStatus.DEFERRED,
                errored=errored,
            )
        return TenantTurn(
            wrote=wrote, completed=completed, deferred=deferred, errored=errored
        )

    def _due_for_close_out(self, batch: PendingBatch) -> bool:
        return batch.seconds_past_deadline > self._ch.deadline_grace_seconds

    def _models_paused(self, batch_id: UUID) -> bool:
        entry = self._batch_models.get(batch_id)
        if entry is None:
            return False
        models = entry[0]
        if not all(self._executor.model_paused(model) for model in models):
            return False
        logger.debug(
            "batch_skipped_model_paused",
            extra={"batch_id": str(batch_id), "models": sorted(models)},
        )
        return True

    def _set_aside(self, batch: PendingBatch) -> bool:
        since = self._quarantined.get(batch.batch_id)
        if since is None:
            return False
        return (
            not self._due_for_close_out(batch)
            or time.monotonic() - since < CLOSE_OUT_RETRY_SECONDS
        )

    def _record_failure(self, batch_id: UUID, exc: Exception) -> None:
        transient = is_transient(exc)
        failures = self._failures.get(batch_id, (0, 0.0))[0]
        if not transient:
            failures += 1
        # A failed close-out of a set-aside batch restarts its wait.
        quarantined = (
            batch_id in self._quarantined or failures >= QUARANTINE_AFTER_FAILURES
        )
        if quarantined:
            self._failures.pop(batch_id, None)
            self._quarantined[batch_id] = time.monotonic()
        elif not transient:
            self._failures[batch_id] = (failures, time.monotonic())
        logger.error(
            "tenant_error",
            extra={
                "database": self._ch.database,
                "batch_id": str(batch_id),
                **error_fields(exc),
                "transient": transient,
                "consecutive_failures": failures,
                "quarantined": quarantined,
            },
        )

    def _forget_old_batch_state(self) -> None:
        cutoff = time.monotonic() - BATCH_STATE_RETENTION_SECONDS
        for state in (self._started_batches, self._quarantined):
            for batch_id in [b for b, at in state.items() if at < cutoff]:
                del state[batch_id]
        for timed in (self._failures, self._batch_models):
            for batch_id in [b for b, (_, at) in timed.items() if at < cutoff]:
                del timed[batch_id]

    def _maybe_publish_worker_info(self) -> None:
        """Publish the worker info to this tenant when it is first served, then
        every WORKER_INFO_REPUBLISH_SECONDS. Called at the start of the tenant's
        turn and after each page.

        Best-effort: a failure is logged, retried after WORKER_INFO_RETRY_SECONDS,
        and never stops batch processing. A stopping worker doesn't publish.
        """
        # After a rollback, the replacement worker's startup row must stay the
        # newest, so a worker finishing its page during shutdown doesn't write.
        if self._should_stop:
            return
        now = time.monotonic()
        if self._worker_info_next_at is not None and now < self._worker_info_next_at:
            return
        info = self._worker_info
        try:
            self._ch.write_worker_info(info.cloud, info.provider, info.capabilities)
        except Exception as exc:  # noqa: BLE001 — best-effort metadata write
            logger.warning("worker_info_write_failed", extra=error_fields(exc))
            self._worker_info_next_at = now + WORKER_INFO_RETRY_SECONDS
            return
        self._worker_info_next_at = now + WORKER_INFO_REPUBLISH_SECONDS

    def take_turn(self, batch: PendingBatch) -> BatchTurn:
        """Close out a batch past its deadline and grace; otherwise process one
        page of it."""
        if self._due_for_close_out(batch):
            return self.close_out_batch(batch)
        return self.process_batch_page(batch.batch_id)

    def close_out_batch(self, batch: PendingBatch) -> BatchTurn:
        """Fail every row of ``batch`` without a result and mark it complete,
        without a model call: its reader has stopped waiting."""
        if self._should_stop:
            return self._interrupted(batch.batch_id, 0)
        closed = self._ch.fail_remaining_rows(batch.batch_id, DEADLINE_PASSED_ERROR)
        logger.warning(
            "batch_deadline_passed",
            extra={
                "database": self._ch.database,
                "batch_id": str(batch.batch_id),
                "rows_closed": closed,
                "deadline_source": "recorded" if batch.deadline_recorded else "default",
                "seconds_past_deadline": batch.seconds_past_deadline,
            },
        )
        return replace(self._complete_batch(batch.batch_id), results_written=closed)

    def process_batch_page(self, batch_id: UUID) -> BatchTurn:
        """Process one page of a batch's rows without a result.

        Returns COMPLETED when the batch has no rows left without a result and
        is now marked complete, PAGE_WRITTEN when the page's results are written
        and the batch may have more rows, DEFERRED when some rows were left without a
        result, and INTERRUPTED when the worker is stopping.
        """
        # A stopping worker doesn't start another page. The batch keeps its
        # remaining rows and stays pending for the next worker.
        if self._should_stop:
            return self._interrupted(batch_id, 0)

        rows = self._ch.get_batch_rows(batch_id)
        if not rows:
            return self._complete_batch(batch_id)

        if batch_id not in self._started_batches:
            logger.info("batch_started", extra={"batch_id": str(batch_id)})
            self._started_batches[batch_id] = time.monotonic()

        # The fetch reads one row past the page, to tell whether the page is
        # the batch's last.
        page = rows[: self._ch.batch_page_size]
        more_rows = len(rows) > len(page)
        logger.info(
            "batch_page_fetched",
            extra={"batch_id": str(batch_id), "rows": len(page)},
        )
        results_written, deferred_rows = self._write_results_in_chunks(
            self._executor.process_batch_iter(page, database=self._ch.database)
        )
        self._maybe_publish_worker_info()
        if not deferred_rows:
            self._batch_models.pop(batch_id, None)
            # With no row past this page, it was the batch's last, so complete
            # the batch now rather than on the tenant's next turn, a pass later.
            if not more_rows:
                return replace(
                    self._complete_batch(batch_id), results_written=results_written
                )
            return BatchTurn(TurnStatus.PAGE_WRITTEN, 0, results_written)

        self._batch_models[batch_id] = (
            frozenset(row.model_id for row in page),
            time.monotonic(),
        )

        # Deferred rows have no result, so the next page would fetch them again
        # straight away. End the turn and let a later pass retry them. Rows
        # deferred because the worker is stopping, possibly alongside throttled
        # ones, leave the batch for the next worker.
        if self._should_stop:
            return self._interrupted(batch_id, deferred_rows, results_written)
        _, total_completed, total_failed = self._ch.get_batch_counts(batch_id)
        logger.info(
            "batch_deferred",
            extra={
                "batch_id": str(batch_id),
                "deferred_rows": deferred_rows,
                "completed": total_completed,
                "failed": total_failed,
            },
        )
        return BatchTurn(TurnStatus.DEFERRED, deferred_rows, results_written)

    def _complete_batch(self, batch_id: UUID) -> BatchTurn:
        """Mark a batch with no rows left complete."""
        total_rows, total_completed, total_failed = self._ch.get_batch_counts(
            batch_id
        )
        self._quarantined.pop(batch_id, None)
        self._batch_models.pop(batch_id, None)
        if self._started_batches.pop(batch_id, None) is not None:
            logger.info(
                "batch_completed",
                extra={
                    "batch_id": str(batch_id),
                    "completed": total_completed,
                    "failed": total_failed,
                },
            )
        elif total_completed + total_failed == 0:
            logger.info("batch_empty", extra={"batch_id": str(batch_id)})
        else:
            logger.info(
                "batch_recovering",
                extra={
                    "batch_id": str(batch_id),
                    "completed": total_completed,
                    "failed": total_failed,
                },
            )

        self._write_batch_status_with_retry(
            batch_id, "complete", total_rows, total_completed, total_failed
        )
        logger.info(
            "batch_status_written",
            extra={"batch_id": str(batch_id), "status": "complete"},
        )
        return BatchTurn(TurnStatus.COMPLETED)

    @staticmethod
    def _interrupted(
        batch_id: UUID, deferred_rows: int, results_written: int = 0
    ) -> BatchTurn:
        logger.info(
            "batch_interrupted",
            extra={"batch_id": str(batch_id), "deferred_rows": deferred_rows},
        )
        return BatchTurn(TurnStatus.INTERRUPTED, deferred_rows, results_written)

    def _write_results_in_chunks(
        self, results: Iterable[StreamItem]
    ) -> tuple[int, int]:
        """Write results in chunks. Returns how many results were written and
        how many rows were deferred.

        Once the worker is stopping, the results already held are written at
        the stream's flush point, and each later result as it arrives. So a kill
        while slow calls drain loses only those calls.
        """
        pending: list[LLMResult] = []
        written = 0
        deferred = 0

        for result in results:
            if isinstance(result, FlushPoint):
                if pending:
                    self._write_results_with_retry(pending)
                    written += len(pending)
                    pending = []
                continue
            if isinstance(result, Deferred):
                deferred += 1
                continue
            pending.append(result)
            if len(pending) >= RESULT_WRITE_BATCH_SIZE or self._should_stop:
                self._write_results_with_retry(pending)
                written += len(pending)
                pending = []

        if pending:
            self._write_results_with_retry(pending)
            written += len(pending)
        return written, deferred

    def _write_results_with_retry(self, results: list[LLMResult]) -> None:
        retrying = Retrying(
            retry=retry_if_exception_type(ClickHouseError),
            stop=stop_after_attempt(RESULT_WRITE_MAX_ATTEMPTS),
            wait=wait_exponential(multiplier=1, max=self._poll_interval),
            reraise=True,
            before_sleep=lambda state: logger.warning(
                "results_write_retry",
                extra={
                    "attempt": state.attempt_number,
                    "max_attempts": RESULT_WRITE_MAX_ATTEMPTS,
                    "results": len(results),
                    **error_fields(
                        state.outcome.exception() if state.outcome else None
                    ),
                },
            ),
        )
        for attempt in retrying:
            with attempt:
                self._ch.write_results(results)

    def _write_batch_status_with_retry(
        self,
        batch_id: UUID,
        status: str,
        total_rows: int,
        completed_rows: int,
        failed_rows: int,
    ) -> None:
        retrying = Retrying(
            retry=retry_if_exception_type(ClickHouseError),
            stop=stop_after_attempt(BATCH_STATUS_WRITE_MAX_ATTEMPTS),
            wait=wait_exponential(multiplier=1, max=self._poll_interval),
            reraise=True,
            before_sleep=lambda state: logger.warning(
                "batch_status_write_retry",
                extra={
                    "batch_id": str(batch_id),
                    "attempt": state.attempt_number,
                    "max_attempts": BATCH_STATUS_WRITE_MAX_ATTEMPTS,
                    **error_fields(
                        state.outcome.exception() if state.outcome else None
                    ),
                },
            ),
        )
        for attempt in retrying:
            with attempt:
                self._ch.write_batch_status(
                    batch_id, status, total_rows, completed_rows, failed_rows
                )


class LLMWorkerService:
    """Serves every tenant the worker discovers, taking turns between them.

    Each pass rediscovers the tenants and gives each tenant one turn (see
    ``TenantWorker.take_tenant_turn``). A busy tenant therefore gets one page
    that makes progress per pass however long its backlog, and a new batch or
    tenant is seen on the next pass. Tenants take their turns one at a time, so
    deadline order holds within a tenant, not across tenants. An error in a
    tenant's turn ends that turn and the others carry on. An authentication
    failure ends the worker.
    """

    def __init__(
        self,
        tenants: TenantRegistry,
        executor: BatchExecutor,
        poll_interval: float,
        *,
        worker_info: WorkerInfo,
        stop_event: threading.Event,
    ):
        self._tenants = tenants
        self._executor = executor
        self._poll_interval = poll_interval
        self._worker_info = worker_info
        # Set on SIGTERM/SIGINT or stop(); shared with the executor and every TenantWorker.
        self._stop_event = stop_event
        self._workers: dict[str, TenantWorker] = {}

    @property
    def _should_stop(self) -> bool:
        return self._stop_event.is_set()

    def run(self) -> None:
        self._install_signal_handlers()
        logger.info("worker_started", extra={"poll_interval": self._poll_interval})
        while not self._should_stop:
            # Wait only when the pass wrote nothing: there was nothing to do,
            # every row was deferred, or discovery failed. Polling again at once
            # would refetch rows the backend is still throttling.
            if not self._run_pass():
                self._idle_wait()
        logger.info("worker_stopped")

    def _run_pass(self) -> bool:
        """Run one pass over every tenant. Returns whether it wrote anything."""
        if not self._tenants.refresh() or self._should_stop:
            return False
        databases = self._tenants.databases
        for database in list(self._workers):
            if database not in databases:
                del self._workers[database]

        started = time.monotonic()
        turns = completed = deferred = errored = 0
        wrote = False
        for database in databases:
            if self._should_stop:
                break
            try:
                with database_log_context(database):
                    turn = self._worker(database).take_tenant_turn()
            except Exception as exc:
                if is_fatal(exc):
                    raise
                logger.error(
                    "tenant_error", extra={"database": database, **error_fields(exc)}
                )
                errored += 1
                continue
            turns += 1
            wrote = wrote or turn.wrote
            completed += turn.completed
            deferred += turn.deferred
            errored += turn.errored

        logger.info(
            "tenant_pass_completed",
            extra={
                "tenants": len(databases),
                "turns": turns,
                "batches_completed": completed,
                "turns_deferred": deferred,
                "tenants_errored": errored,
                "duration_ms": round((time.monotonic() - started) * 1000),
            },
        )
        return wrote

    def _worker(self, database: str) -> TenantWorker:
        worker = self._workers.get(database)
        if worker is None:
            worker = TenantWorker(
                self._tenants.client(database),
                self._executor,
                self._poll_interval,
                worker_info=self._worker_info,
                stop_event=self._stop_event,
            )
            self._workers[database] = worker
        return worker

    def _idle_wait(self) -> None:
        """Wait one poll interval, returning early if the worker is stopping."""
        self._stop_event.wait(self._poll_interval)

    def stop(self) -> None:
        self._stop_event.set()

    def _install_signal_handlers(self) -> None:
        signal.signal(signal.SIGTERM, self._handle_signal)
        signal.signal(signal.SIGINT, self._handle_signal)

    def _handle_signal(self, signum: int, _frame: FrameType | None) -> None:
        sig_name = signal.Signals(signum).name
        logger.info("signal_received", extra={"signal": sig_name})
        self._stop_event.set()


def run() -> None:
    """Run the worker until it is stopped. An unexpected error is logged without
    its message and exits the process non-zero, so the orchestrator restarts it."""
    try:
        _run()
    except Exception as exc:
        logger.critical("worker_crashed", extra=error_fields(exc), exc_info=exc)
        sys.exit(1)


def tenant_client_factory(config: ServiceConfig) -> Callable[[str], ClickHouseClient]:
    """Build a tenant's client: bound to its database, with the configured
    limits. Every query uses unqualified table names, so the binding is what
    keeps each tenant's reads and writes in its own database."""

    def connect(database: str) -> ClickHouseClient:
        return ClickHouseClient(
            config.clickhouse,
            database,
            pending_batch_limit=config.pending_batch_limit,
            batch_page_size=config.batch_page_size,
            deadline_grace_seconds=config.deadline_grace_seconds,
        )

    return connect


def _run() -> None:
    config = load_config()
    provider_config = load_provider_config(os.environ.get("LLM_PROVIDER", "bedrock"))
    tenants = TenantRegistry(
        ClickHouseClient(config.clickhouse),
        tenant_client_factory(config),
        pinned=config.database,
    )
    provider = create_provider(provider_config, max_concurrency=config.max_workers)
    # One stop signal for the whole worker: the service sets it on SIGTERM/SIGINT.
    stop_event = threading.Event()
    executor = BatchExecutor(
        provider,
        config.max_workers,
        config.retry_max_attempts,
        config.retry_max_backoff,
        throttle_gate=ThrottleGate(
            config.throttle_pause_min_seconds, config.throttle_pause_max_seconds
        ),
        stop_event=stop_event,
        max_row_age_seconds=config.throttle_max_row_age_seconds,
    )
    service = LLMWorkerService(
        tenants,
        executor,
        config.poll_interval,
        worker_info=WorkerInfo(
            cloud=provider_config.cloud,
            provider=provider_config.provider,
            capabilities=provider.capabilities,
        ),
        stop_event=stop_event,
    )
    try:
        service.run()
    finally:
        tenants.close()


if __name__ == "__main__":
    run()
