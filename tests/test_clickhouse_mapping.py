"""Row-mapping tests for ClickHouseClient that need no ClickHouse server.

tests/test_clickhouse.py is marked ``clickhouse`` and doesn't run by default,
so the column-to-field mapping is checked here against a mocked client.
"""

from unittest.mock import MagicMock
from uuid import UUID

import pytest

from llm_worker.clickhouse import ClickHouseClient, LLMInput
from llm_worker.config import ClickHouseConfig

BATCH_1 = UUID("00000000-0000-0000-0000-000000000001")
ROW_1 = UUID("00000000-0000-0000-0000-000000000011")


def test_get_batch_rows_maps_every_column(mocker):
    mock_client = mocker.Mock()
    mock_client.query.return_value.result_rows = [
        (BATCH_1, ROW_1, "model-1", "hello", '{"t": 1}', '{"tools": []}', 42),
    ]

    rows = ClickHouseClient(client=mock_client).get_batch_rows(BATCH_1)

    assert rows == [
        LLMInput(
            batch_id=BATCH_1,
            row_id=ROW_1,
            model_id="model-1",
            prompt="hello",
            params='{"t": 1}',
            tool_config='{"tools": []}',
            age_seconds=42,
        )
    ]


def test_get_batch_rows_selects_age_from_clickhouse_clock(mocker):
    mock_client = mocker.Mock()
    mock_client.query.return_value.result_rows = []

    ClickHouseClient(client=mock_client).get_batch_rows(BATCH_1)

    sql = mock_client.query.call_args.args[0]
    assert "dateDiff('second', created_at, now()) AS age_seconds" in sql


_CONFIG = ClickHouseConfig(
    host="ch", port=8443, user="llm_worker", password="pw", ca_cert=""
)


def test_binds_the_connection_to_the_given_database(mocker):
    get_client = mocker.patch("llm_worker.clickhouse.clickhouse_connect.get_client")

    ClickHouseClient(_CONFIG, "tenant_a")

    assert get_client.call_args.kwargs["database"] == "tenant_a"
    assert get_client.call_args.kwargs["username"] == "llm_worker"


def test_connects_without_a_database_for_discovery(mocker):
    get_client = mocker.patch("llm_worker.clickhouse.clickhouse_connect.get_client")

    ClickHouseClient(_CONFIG)

    assert "database" not in get_client.call_args.kwargs


@pytest.mark.parametrize(
    "port, ca_cert, secure, verify",
    [
        (8443, "", True, True),
        (443, "", True, True),
        (8443, "/ca.pem", True, "/ca.pem"),
        (9440, "/ca.pem", True, "/ca.pem"),
        (8123, "", False, True),
    ],
)
def test_uses_tls_on_the_tls_ports_or_with_a_ca(mocker, port, ca_cert, secure, verify):
    get_client = mocker.patch("llm_worker.clickhouse.clickhouse_connect.get_client")
    config = ClickHouseConfig(
        host="ch", port=port, user="llm_worker", password="pw", ca_cert=ca_cert
    )

    ClickHouseClient(config)

    assert get_client.call_args.kwargs["secure"] is secure
    assert get_client.call_args.kwargs["verify"] == verify


def test_close_closes_the_connection():
    raw = MagicMock()

    ClickHouseClient(client=raw).close()

    raw.close.assert_called_once_with()
