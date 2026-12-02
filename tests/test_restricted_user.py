"""The worker as its restricted ClickHouse user, against the chart's real schema.

Each test builds tenant databases from the vendored chart schema, creates a user
holding only the chart's worker grants on some of them, and runs the real
service as that user. The server should be configured like
``tests/clickhouse/config.xml``: a one-node cluster and the access controls a
real install uses.
"""

import threading
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from unittest.mock import MagicMock
from uuid import UUID

import clickhouse_connect
import pytest
from clickhouse_connect.driver.client import Client
from clickhouse_connect.driver.exceptions import DatabaseError

from llm_worker.clickhouse import ClickHouseClient
from llm_worker.config import BedrockConfig, ClickHouseConfig
from llm_worker.executor import BatchExecutor
from llm_worker.main import DEADLINE_PASSED_ERROR, LLMWorkerService, WorkerInfo
from llm_worker.providers.bedrock import BedrockProvider
from llm_worker.tenants import TenantRegistry, discover_tenants
from llm_worker.throttle import ThrottleGate
from tests.conftest import CH_HOST, CH_HTTP_PORT, CH_PASSWORD, CH_USER, SCHEMAS
from tests.schema_helpers import schema_statements, worker_grant_statements

pytestmark = [pytest.mark.clickhouse]

ROWS_PER_TENANT = 3


@dataclass
class Install:
    """Tenant databases built from the chart schema, a database that isn't a
    tenant, and the worker's restricted user."""

    admin: Client
    tenants: list[str]
    other: str
    user: str
    password: str
    with_wait_column: bool

    @property
    def config(self) -> ClickHouseConfig:
        return ClickHouseConfig(
            host=CH_HOST,
            port=CH_HTTP_PORT,
            user=self.user,
            password=self.password,
            ca_cert="",
        )

    def grant(self, database: str) -> None:
        for statement in worker_grant_statements(database, self.user):
            self.admin.command(statement)


def _admin() -> Client:
    return clickhouse_connect.get_client(
        host=CH_HOST, port=CH_HTTP_PORT, username=CH_USER, password=CH_PASSWORD
    )


def _create_database(admin: Client, database: str, with_wait_column: bool) -> None:
    admin.command(f"CREATE DATABASE {database} ON CLUSTER '{{cluster}}'")
    for statement in schema_statements(database, with_wait_column=with_wait_column):
        admin.command(statement)


@pytest.fixture(params=list(SCHEMAS), ids=list(SCHEMAS))
def install(request) -> Iterator[Install]:
    admin = _admin()
    suffix = uuid.uuid4().hex[:8]
    tenants = [f"worker_tenant_a_{suffix}", f"worker_tenant_b_{suffix}"]
    other = f"worker_other_{suffix}"
    with_wait_column = SCHEMAS[request.param]
    for database in [*tenants, other]:
        _create_database(admin, database, with_wait_column)
    user, password = f"llm_worker_{suffix}", uuid.uuid4().hex
    admin.command(f"CREATE USER {user} IDENTIFIED BY '{password}'")
    try:
        yield Install(admin, tenants, other, user, password, with_wait_column)
    finally:
        admin.command(f"DROP USER IF EXISTS {user}")
        for database in [*tenants, other]:
            admin.command(
                f"DROP DATABASE IF EXISTS {database} ON CLUSTER '{{cluster}}' SYNC"
            )


def _seed(admin: Client, database: str, batch_id: UUID) -> list[UUID]:
    """Add a pending batch of rows to ``database`` and return their row ids."""
    row_ids = [uuid.uuid4() for _ in range(ROWS_PER_TENANT)]
    admin.insert(
        f"{database}.llm_inputs",
        [[batch_id, row_id, "model-1", "hello", "{}", ""] for row_id in row_ids],
        column_names=["batch_id", "row_id", "model_id", "prompt", "params", "tool_config"],
    )
    admin.insert(
        f"{database}.llm_batches", [[batch_id, "pending"]], column_names=["batch_id", "status"]
    )
    return row_ids


def _seed_overdue(admin: Client, database: str, batch_id: UUID, age_seconds: int) -> list[UUID]:
    """Like ``_seed``, but the pending row was created ``age_seconds`` ago on the
    server's clock and records no wait, so it runs on both schemas."""
    row_ids = [uuid.uuid4() for _ in range(ROWS_PER_TENANT)]
    admin.insert(
        f"{database}.llm_inputs",
        [[batch_id, row_id, "model-1", "hello", "{}", ""] for row_id in row_ids],
        column_names=["batch_id", "row_id", "model_id", "prompt", "params", "tool_config"],
    )
    admin.command(
        f"INSERT INTO {database}.llm_batches (batch_id, status, created_at)"
        f" VALUES ('{batch_id}', 'pending', now() - {age_seconds})"
    )
    return row_ids


def _service(install: Install) -> LLMWorkerService:
    boto = MagicMock()
    boto.converse.return_value = {
        "output": {"message": {"content": [{"text": "ok"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1},
    }
    stop_event = threading.Event()
    executor = BatchExecutor(
        BedrockProvider(BedrockConfig(region="us-east-1"), boto_client=boto),
        2,
        1,
        0,
        throttle_gate=ThrottleGate(0.01, 0.01),
        stop_event=stop_event,
        max_row_age_seconds=600,
    )
    config = install.config
    return LLMWorkerService(
        TenantRegistry(
            ClickHouseClient(config), lambda database: ClickHouseClient(config, database)
        ),
        executor,
        0.01,
        worker_info=WorkerInfo("aws", "bedrock", BedrockProvider.capabilities),
        stop_event=stop_event,
    )


def _run_until_idle(service: LLMWorkerService, max_passes: int = 10) -> None:
    """Run passes until one writes nothing, as the worker does before it idles."""
    for _ in range(max_passes):
        if not service._run_pass():
            return
    raise AssertionError(f"still writing after {max_passes} passes")


def _result_row_ids(admin: Client, database: str) -> set[UUID]:
    return {
        row[0]
        for row in admin.query(f"SELECT row_id FROM {database}.llm_results").result_rows
    }


def _is_complete(admin: Client, database: str, batch_id: UUID) -> bool:
    return bool(
        admin.query(
            f"SELECT count() FROM {database}.llm_batches"
            " WHERE batch_id = {batch_id:UUID} AND status = 'complete'",
            parameters={"batch_id": batch_id},
        ).result_rows[0][0]
    )


class TestDiscovery:
    def test_finds_exactly_the_granted_databases(self, install):
        install.grant(install.tenants[0])
        install.grant(install.tenants[1])

        assert discover_tenants(ClickHouseClient(install.config)) == sorted(install.tenants)

    def test_fallback_finds_the_same_databases(self, install, mocker):
        install.grant(install.tenants[0])
        install.grant(install.tenants[1])
        client = ClickHouseClient(install.config)
        # A real server lists only granted databases in system.tables rather than
        # denying it, so the denial is forced; SHOW DATABASES and EXISTS TABLE
        # run for real as the restricted user.
        mocker.patch.object(
            client,
            "databases_with_table",
            side_effect=DatabaseError("Received ClickHouse exception, code: 497, x"),
        )

        assert discover_tenants(client) == sorted(install.tenants)

    def test_column_check_sees_the_tenants_schema(self, install):
        install.grant(install.tenants[0])
        client = ClickHouseClient(install.config, install.tenants[0])

        assert (
            client._has_column("llm_batches", "max_wait_seconds")
            is install.with_wait_column
        )
        assert client._has_column("llm_worker_info", "capabilities") is True


class TestServing:
    def test_one_tenant(self, install):
        a, b = install.tenants
        install.grant(a)
        batch_a, batch_b = uuid.uuid4(), uuid.uuid4()
        rows_a = _seed(install.admin, a, batch_a)
        _seed(install.admin, b, batch_b)

        _run_until_idle(_service(install))

        assert _result_row_ids(install.admin, a) == set(rows_a)
        assert _is_complete(install.admin, a, batch_a)
        # B isn't granted, so the worker never touched it.
        assert _result_row_ids(install.admin, b) == set()
        assert not _is_complete(install.admin, b, batch_b)

    def test_an_overdue_batch_is_closed_out_as_the_restricted_user(self, install):
        a, _ = install.tenants
        install.grant(a)
        batch = uuid.uuid4()
        rows = _seed_overdue(install.admin, a, batch, 1200)

        _run_until_idle(_service(install))

        results = install.admin.query(
            f"SELECT row_id, status, error FROM {a}.llm_results"
        ).result_rows
        assert {row_id for row_id, _, _ in results} == set(rows)
        assert {(status, error) for _, status, error in results} == {
            ("failed", DEADLINE_PASSED_ERROR)
        }
        assert _is_complete(install.admin, a, batch)

    def test_two_tenants_stay_apart(self, install):
        a, b = install.tenants
        install.grant(a)
        install.grant(b)
        batch_a, batch_b = uuid.uuid4(), uuid.uuid4()
        rows_a = _seed(install.admin, a, batch_a)
        rows_b = _seed(install.admin, b, batch_b)

        _run_until_idle(_service(install))

        assert _result_row_ids(install.admin, a) == set(rows_a)
        assert _result_row_ids(install.admin, b) == set(rows_b)
        assert _is_complete(install.admin, a, batch_a)
        assert _is_complete(install.admin, b, batch_b)
        for database in (a, b):
            (cloud,) = install.admin.query(
                f"SELECT cloud FROM {database}.llm_worker_info FINAL"
            ).result_rows[0]
            assert cloud == "aws"

    def test_a_revoke_mid_run_errors_only_that_tenant(self, install, caplog):
        a, b = install.tenants
        install.grant(a)
        install.grant(b)
        service = _service(install)
        _run_until_idle(service)  # both tenants served
        batch_a, batch_b = uuid.uuid4(), uuid.uuid4()
        rows_a = _seed(install.admin, a, batch_a)
        _seed(install.admin, b, batch_b)
        # B still holds llm_batches but loses its inputs: its turn is denied.
        install.admin.command(f"REVOKE SELECT ON {b}.llm_inputs FROM {install.user}")

        _run_until_idle(service)

        assert _result_row_ids(install.admin, a) >= set(rows_a)
        assert _is_complete(install.admin, a, batch_a)
        assert not _is_complete(install.admin, b, batch_b)
        errors = [r for r in caplog.records if r.getMessage() == "tenant_error"]
        assert errors
        assert {(e.database, e.clickhouse_code) for e in errors} == {(b, 497)}
