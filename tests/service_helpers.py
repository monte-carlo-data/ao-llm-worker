"""A worker service over a single tenant, for tests written against one client."""

from unittest.mock import MagicMock

from llm_worker.clickhouse import ClickHouseClient
from llm_worker.main import LLMWorkerService, TenantWorker
from llm_worker.tenants import TenantRegistry

TENANT = "tenant_a"


def one_tenant_registry(ch: ClickHouseClient) -> TenantRegistry:
    discovery = MagicMock()
    discovery.databases_with_table.return_value = [TENANT]
    return TenantRegistry(discovery, lambda _database: ch)


class OneTenantService(LLMWorkerService):
    """The real service, serving one tenant whose client is ``ch``.

    Per-batch calls such as ``process_single_batch`` go to that tenant's worker,
    the same one ``run()`` uses.
    """

    def __init__(self, ch: ClickHouseClient, *args, **kwargs):
        super().__init__(one_tenant_registry(ch), *args, **kwargs)

    @property
    def tenant(self) -> TenantWorker:
        return self._worker(TENANT)

    def __getattr__(self, name: str):
        return getattr(self.tenant, name)
