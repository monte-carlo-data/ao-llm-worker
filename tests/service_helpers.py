"""A worker service over a single tenant, for tests written against one client."""

from unittest.mock import MagicMock

from dataclasses import replace
from uuid import UUID

from llm_worker.clickhouse import ClickHouseClient
from llm_worker.config import DEFAULT_DEADLINE_GRACE_SECONDS
from llm_worker.main import BatchTurn, LLMWorkerService, TenantWorker, TurnStatus
from llm_worker.tenants import TenantRegistry

TENANT = "tenant_a"


def one_tenant_registry(ch: ClickHouseClient) -> TenantRegistry:
    discovery = MagicMock()
    discovery.databases_with_table.return_value = [TENANT]
    return TenantRegistry(discovery, lambda _database: ch)


class OneTenantService(LLMWorkerService):
    """The real service, serving one tenant whose client is ``ch``.

    Per-batch calls such as ``process_batch_page`` go to that tenant's worker, the
    same one ``run()`` uses.
    """

    def __init__(self, ch: ClickHouseClient, *args, **kwargs):
        # A mock client's page size defaults to the worker's, so a fetch with no
        # row past the page is the batch's last.
        if isinstance(ch, MagicMock) and not isinstance(ch.batch_page_size, int):
            ch.batch_page_size = 100
        if isinstance(ch, MagicMock) and not isinstance(ch.deadline_grace_seconds, int):
            ch.deadline_grace_seconds = DEFAULT_DEADLINE_GRACE_SECONDS
        # A mock executor's models are never paused unless a test says so.
        executor = args[0] if args else kwargs.get("executor")
        if isinstance(executor, MagicMock) and not isinstance(
            executor.model_paused.return_value, bool
        ):
            executor.model_paused.return_value = False
        super().__init__(one_tenant_registry(ch), *args, **kwargs)

    @property
    def tenant(self) -> TenantWorker:
        return self._worker(TENANT)

    def __getattr__(self, name: str):
        return getattr(self.tenant, name)


def run_batch_to_end(worker: TenantWorker | OneTenantService, batch_id: UUID) -> BatchTurn:
    """Process pages of one batch until it completes, defers or is interrupted.

    The service gives a batch one page per pass; tests of what a batch's pages
    do call this instead of running passes. The returned turn counts the
    results written across every page.
    """
    results_written = 0
    while True:
        turn = worker.process_batch_page(batch_id)
        results_written += turn.results_written
        if turn.status is not TurnStatus.PAGE_WRITTEN:
            return replace(turn, results_written=results_written)
