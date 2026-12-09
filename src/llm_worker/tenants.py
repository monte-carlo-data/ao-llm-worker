"""The tenant databases this worker serves.

A tenant is a database holding ``llm_batches`` that the worker's ClickHouse user
can see, so enrolling a tenant is a grant, not a configuration change. A
customer-hosted install has one; a shared service has one per tenant. A pinned
database limits the tenants to that one.
"""

import logging
from collections.abc import Callable, Iterable

from clickhouse_connect.driver.exceptions import ClickHouseError

from llm_worker.clickhouse import ClickHouseClient
from llm_worker.errors import ACCESS_DENIED, clickhouse_code, error_fields, is_fatal

logger = logging.getLogger(__name__)

TENANT_TABLE = "llm_batches"


def discover_tenants(client: ClickHouseClient) -> list[str]:
    """The databases holding ``llm_batches`` that ``client``'s user can see.

    Reads ``system.tables``, which lists only databases the user has grants on.
    If that read is denied (497), falls back to checking each database
    ``SHOW DATABASES`` lists.
    """
    try:
        databases = client.databases_with_table(TENANT_TABLE)
        path = "system_tables"
    except ClickHouseError as exc:
        if clickhouse_code(exc) != ACCESS_DENIED:
            raise
        databases = [
            database
            for database in client.show_databases()
            if _holds_tenant_table(client, database)
        ]
        path = "show_databases"
    logger.info("tenant_discovery", extra={"path": path, "tenants": len(databases)})
    return sorted(databases)


def _holds_tenant_table(client: ClickHouseClient, database: str) -> bool:
    try:
        return client.table_exists(database, TENANT_TABLE)
    except ClickHouseError as exc:
        # No grant on the database: not one of this worker's tenants.
        if clickhouse_code(exc) == ACCESS_DENIED:
            return False
        raise


class TenantRegistry:
    """The current tenant set, with a ClickHouse client for each tenant.

    A tenant's client is built on first use, so a tenant whose connection fails
    affects only its own turn. Dropping a tenant closes its client. With a
    ``pinned`` database, the tenant set is that database when discovery finds
    it, and empty otherwise: a pinned database never widens what the worker
    serves.
    """

    def __init__(
        self,
        discovery_client: ClickHouseClient,
        connect: Callable[[str], ClickHouseClient],
        *,
        pinned: str | None = None,
    ):
        self._discovery_client = discovery_client
        self._connect = connect
        self._pinned = pinned
        self._warned_pinned_missing = False
        self._databases: list[str] = []
        self._clients: dict[str, ClickHouseClient] = {}
        self._discovered = False
        self._warned_empty = False

    @property
    def databases(self) -> list[str]:
        return list(self._databases)

    def refresh(self) -> bool:
        """Discover the tenant set again. Returns False, keeping the previous
        set, when discovery fails. An authentication failure is raised."""
        try:
            databases = discover_tenants(self._discovery_client)
        except ClickHouseError as exc:
            if is_fatal(exc):
                raise
            logger.error("tenant_discovery_failed", extra=error_fields(exc))
            return False
        if self._pinned is not None:
            databases = self._only_pinned(databases)
        self.update(databases)
        return True

    def _only_pinned(self, databases: list[str]) -> list[str]:
        if self._pinned in databases:
            self._warned_pinned_missing = False
            return [self._pinned]
        # Warn once each time the database goes missing, not on every pass.
        if not self._warned_pinned_missing:
            self._warned_pinned_missing = True
            logger.warning(
                "pinned_database_not_found", extra={"database": self._pinned}
            )
        return []

    def update(self, databases: Iterable[str]) -> None:
        new = sorted(set(databases))
        added = [d for d in new if d not in self._databases]
        removed = [d for d in self._databases if d not in new]
        for database in removed:
            client = self._clients.pop(database, None)
            if client is not None:
                self._close(database, client)
        changed = not self._discovered or added or removed
        self._discovered = True
        self._databases = new
        if changed:
            logger.info(
                "tenants_changed",
                extra={"tenants": new, "added": added, "removed": removed},
            )
        if new:
            self._warned_empty = False
        elif not self._warned_empty:
            self._warned_empty = True
            logger.warning("no_tenants_found")

    def client(self, database: str) -> ClickHouseClient:
        """The tenant's client, built on first use."""
        client = self._clients.get(database)
        if client is None:
            client = self._connect(database)
            self._clients[database] = client
        return client

    def close(self) -> None:
        for database, client in self._clients.items():
            self._close(database, client)
        self._clients.clear()

    @staticmethod
    def _close(database: str, client: ClickHouseClient) -> None:
        try:
            client.close()
        except Exception as exc:  # noqa: BLE001 — closing is best-effort
            logger.warning(
                "tenant_client_close_failed",
                extra={"database": database, **error_fields(exc)},
            )
