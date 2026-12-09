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
    "port, with_ca, secure",
    [
        (8443, False, True),
        (443, False, True),
        (8443, True, True),
        (9440, True, True),
        (8123, False, False),
    ],
)
def test_uses_tls_on_the_tls_ports_or_with_a_ca(
    mocker, tmp_path, port, with_ca, secure
):
    get_client = mocker.patch("llm_worker.clickhouse.clickhouse_connect.get_client")
    ca_cert = ""
    if with_ca:
        ca_cert = str(tmp_path / "ca.pem")
        (tmp_path / "ca.pem").write_text(_PEM)
    config = ClickHouseConfig(
        host="ch", port=port, user="llm_worker", password="pw", ca_cert=ca_cert
    )

    ClickHouseClient(config)

    kwargs = get_client.call_args.kwargs
    assert kwargs["secure"] is secure
    # Verification is always on; a CA bundle only changes what it trusts.
    assert kwargs["verify"] is True
    assert kwargs["ca_cert"] == (ca_cert or None)


def test_an_empty_ca_file_falls_back_to_the_system_trust_store(
    mocker, tmp_path, caplog
):
    get_client = mocker.patch("llm_worker.clickhouse.clickhouse_connect.get_client")
    (tmp_path / "ca.crt").write_text("")
    config = ClickHouseConfig(
        host="ch",
        port=8443,
        user="llm_worker",
        password="pw",
        ca_cert=str(tmp_path / "ca.crt"),
    )

    ClickHouseClient(config)

    assert get_client.call_args.kwargs["verify"] is True
    assert get_client.call_args.kwargs["ca_cert"] is None
    assert "ch_ca_cert_empty" in [r.getMessage() for r in caplog.records]


def test_a_missing_ca_bundle_stops_the_client_from_being_built(mocker, tmp_path):
    get_client = mocker.patch("llm_worker.clickhouse.clickhouse_connect.get_client")
    config = ClickHouseConfig(
        host="ch",
        port=8443,
        user="llm_worker",
        password="pw",
        ca_cert=str(tmp_path / "missing.pem"),
    )

    with pytest.raises(FileNotFoundError):
        ClickHouseClient(config)

    get_client.assert_not_called()


def test_a_ca_bundle_makes_the_connection_verify_the_server(mocker, tmp_path):
    """Built with clickhouse-connect itself, not a mock, so its handling of the
    settings is what's checked. Nothing listens on the port, so the client
    fails to connect once its connection pool is built."""
    from clickhouse_connect.driver import httpclient

    pool_manager = mocker.spy(httpclient, "get_pool_manager")
    (tmp_path / "ca.pem").write_text(_PEM)
    config = ClickHouseConfig(
        host="127.0.0.1",
        port=1,
        user="llm_worker",
        password="pw",
        ca_cert=str(tmp_path / "ca.pem"),
    )

    with pytest.raises(Exception):
        ClickHouseClient(config)

    settings = pool_manager.spy_return.connection_pool_kw
    assert settings["cert_reqs"] == "CERT_REQUIRED"
    assert settings["ca_certs"] == str(tmp_path / "ca.pem")


_PEM = "-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\n"


def test_close_closes_the_connection():
    raw = MagicMock()

    ClickHouseClient(client=raw).close()

    raw.close.assert_called_once_with()
