import logging
from unittest.mock import MagicMock

import pytest
from clickhouse_connect.driver.exceptions import DatabaseError

from llm_worker.tenants import TenantRegistry, discover_tenants


def _clickhouse_error(code: int) -> DatabaseError:
    return DatabaseError(f"Received ClickHouse exception, code: {code}, server response: x")


def _events(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == "llm_worker.tenants"]


class TestDiscoverTenants:
    def test_reads_system_tables(self, caplog):
        caplog.set_level(logging.INFO, logger="llm_worker.tenants")
        client = MagicMock()
        client.databases_with_table.return_value = ["tenant_b", "tenant_a"]

        assert discover_tenants(client) == ["tenant_a", "tenant_b"]
        client.databases_with_table.assert_called_once_with("llm_batches")
        client.show_databases.assert_not_called()
        (record,) = _events(caplog)
        assert record.path == "system_tables"

    def test_falls_back_when_system_tables_is_denied(self, caplog):
        caplog.set_level(logging.INFO, logger="llm_worker.tenants")
        client = MagicMock()
        client.databases_with_table.side_effect = _clickhouse_error(497)
        client.show_databases.return_value = ["system", "tenant_a", "other", "empty"]

        def table_exists(database, table):
            if database in ("system", "other"):
                raise _clickhouse_error(497)
            return database == "tenant_a"

        client.table_exists.side_effect = table_exists

        assert discover_tenants(client) == ["tenant_a"]
        (record,) = _events(caplog)
        assert record.path == "show_databases"

    def test_other_errors_propagate(self):
        client = MagicMock()
        client.databases_with_table.side_effect = _clickhouse_error(159)

        with pytest.raises(DatabaseError):
            discover_tenants(client)

    def test_fallback_propagates_other_errors(self):
        client = MagicMock()
        client.databases_with_table.side_effect = _clickhouse_error(497)
        client.show_databases.return_value = ["tenant_a"]
        client.table_exists.side_effect = _clickhouse_error(159)

        with pytest.raises(DatabaseError):
            discover_tenants(client)


def _registry(
    *discovered: list[str] | Exception, pinned: str | None = None
) -> tuple[TenantRegistry, dict]:
    discovery = MagicMock()
    discovery.databases_with_table.side_effect = list(discovered)
    built: dict[str, list[MagicMock]] = {}

    def connect(database: str) -> MagicMock:
        client = MagicMock(name=database)
        built.setdefault(database, []).append(client)
        return client

    return TenantRegistry(discovery, connect, pinned=pinned), built


class TestTenantRegistry:
    def test_builds_a_client_on_first_use_only(self):
        registry, built = _registry(["tenant_a", "tenant_b"])

        assert registry.refresh() is True
        assert built == {}
        first = registry.client("tenant_a")

        assert registry.client("tenant_a") is first
        assert list(built) == ["tenant_a"]

    def test_dropping_a_tenant_closes_its_client(self):
        registry, built = _registry(["tenant_a", "tenant_b"], ["tenant_b"])
        registry.refresh()
        client_a = registry.client("tenant_a")

        registry.refresh()

        assert registry.databases == ["tenant_b"]
        client_a.close.assert_called_once_with()

    def test_a_re_added_tenant_gets_a_new_client(self):
        registry, built = _registry(["tenant_a"], [], ["tenant_a"])
        registry.refresh()
        old = registry.client("tenant_a")
        registry.refresh()
        registry.refresh()

        assert registry.client("tenant_a") is not old
        assert len(built["tenant_a"]) == 2

    def test_logs_the_set_at_startup_and_on_change_only(self, caplog):
        caplog.set_level(logging.INFO, logger="llm_worker.tenants")
        registry, _ = _registry(["tenant_a"], ["tenant_a"], ["tenant_a", "tenant_b"])

        for _ in range(3):
            registry.refresh()

        changes = [r for r in _events(caplog) if r.getMessage() == "tenants_changed"]
        assert [(r.tenants, r.added, r.removed) for r in changes] == [
            (["tenant_a"], ["tenant_a"], []),
            (["tenant_a", "tenant_b"], ["tenant_b"], []),
        ]

    def test_warns_once_while_there_are_no_tenants(self, caplog):
        caplog.set_level(logging.INFO, logger="llm_worker.tenants")
        registry, _ = _registry([], [], ["tenant_a"], [])

        for _ in range(4):
            registry.refresh()

        warnings = [r for r in _events(caplog) if r.getMessage() == "no_tenants_found"]
        assert len(warnings) == 2  # at startup, and again after tenants came and went

    def test_discovery_failure_keeps_the_previous_set(self, caplog):
        caplog.set_level(logging.INFO, logger="llm_worker.tenants")
        registry, _ = _registry(["tenant_a"], _clickhouse_error(159))
        registry.refresh()
        client = registry.client("tenant_a")

        assert registry.refresh() is False

        assert registry.databases == ["tenant_a"]
        assert registry.client("tenant_a") is client
        client.close.assert_not_called()
        assert "tenant_discovery_failed" in [r.getMessage() for r in _events(caplog)]

    def test_authentication_failure_is_raised(self):
        registry, _ = _registry(_clickhouse_error(516))

        with pytest.raises(DatabaseError):
            registry.refresh()

    def test_close_closes_every_client(self):
        registry, _ = _registry(["tenant_a", "tenant_b"])
        registry.refresh()
        clients = [registry.client("tenant_a"), registry.client("tenant_b")]

        registry.close()

        for client in clients:
            client.close.assert_called_once_with()


class TestPinnedDatabase:
    def test_serves_only_the_pinned_database(self):
        registry, _ = _registry(
            ["otel_traces", "staging", "prod"], pinned="otel_traces"
        )

        registry.refresh()

        assert registry.databases == ["otel_traces"]

    def test_never_widens_to_other_databases_when_it_is_missing(self, caplog):
        registry, _ = _registry(["staging", "prod"], pinned="otel_traces")

        assert registry.refresh() is True

        assert registry.databases == []
        events = [r.getMessage() for r in _events(caplog)]
        assert events.count("pinned_database_not_found") == 1

    def test_warns_once_each_time_it_goes_missing(self, caplog):
        registry, _ = _registry([], [], ["otel_traces"], [], pinned="otel_traces")

        for _ in range(4):
            registry.refresh()

        events = [r.getMessage() for r in _events(caplog)]
        assert events.count("pinned_database_not_found") == 2

    def test_unpinned_serves_every_discovered_database(self):
        registry, _ = _registry(["tenant_a", "tenant_b"])

        registry.refresh()

        assert registry.databases == ["tenant_a", "tenant_b"]
