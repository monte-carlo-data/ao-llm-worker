import os

import pytest

from llm_worker.clickhouse import ClickHouseClient
from tests.schema_helpers import schema_statements

CH_HOST = os.getenv("CLICKHOUSE_HOST", "127.0.0.1")
CH_HTTP_PORT = int(os.getenv("CLICKHOUSE_HTTP_PORT", "8123"))
CH_USER = os.getenv("CLICKHOUSE_USER", "default")
CH_PASSWORD = os.getenv("CLICKHOUSE_PASSWORD", "")
SCHEMAS = {
    # The chart's schema as vendored, without llm_batches.max_wait_seconds.
    "chart": False,
    # A newer schema with the column.
    "with_wait": True,
}


@pytest.fixture(scope="session", params=list(SCHEMAS), ids=list(SCHEMAS))
def ch_client(request):
    """A ClickHouseClient on a test database built from the chart's schema, once
    per schema."""
    import clickhouse_connect

    database = f"llm_worker_test_{request.param}"
    raw_client = clickhouse_connect.get_client(
        host=CH_HOST,
        port=CH_HTTP_PORT,
        username=CH_USER,
        password=CH_PASSWORD,
    )
    raw_client.command(f"DROP DATABASE IF EXISTS {database} ON CLUSTER '{{cluster}}' SYNC")
    raw_client.command(f"CREATE DATABASE {database} ON CLUSTER '{{cluster}}'")
    for statement in schema_statements(
        database, with_wait_column=SCHEMAS[request.param]
    ):
        raw_client.command(statement)
    raw_client.database = database

    yield ClickHouseClient(client=raw_client)

    raw_client.command(f"DROP DATABASE IF EXISTS {database} ON CLUSTER '{{cluster}}' SYNC")


@pytest.fixture(autouse=True)
def clean_tables(request):
    """Truncate tables before each test that uses the ClickHouse client."""
    if "ch_client" not in request.fixturenames:
        yield
        return
    ch_client = request.getfixturevalue("ch_client")
    ch_client._client.command("TRUNCATE TABLE llm_inputs")
    ch_client._client.command("TRUNCATE TABLE llm_results")
    ch_client._client.command("TRUNCATE TABLE llm_batches")
    ch_client._client.command("TRUNCATE TABLE llm_worker_info")
    yield
