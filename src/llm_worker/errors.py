"""Classifies exceptions (fatal, transient) and describes them for logs.

The descriptions leave out the exception's content.

An exception's message can echo prompt text, model output, or SQL with row data,
so logs name an exception by its type and, for a ClickHouse server error, its
numeric code. A row's error text is still written to ``llm_results.error`` in
the tenant's own database.
"""

import re

from clickhouse_connect.driver.exceptions import ClickHouseError, OperationalError

_CLICKHOUSE_CODE = re.compile(r"Received ClickHouse exception, code: (\d+)")


# ClickHouse server error codes the worker acts on.
ACCESS_DENIED = 497
AUTHENTICATION_FAILED = 516

# Server errors that say nothing about the batch being worked on: the server was
# busy, short of memory, or lost its connection or Keeper session.
_TRANSIENT_CODES = frozenset(
    {
        159,  # TIMEOUT_EXCEEDED
        202,  # TOO_MANY_SIMULTANEOUS_QUERIES
        209,  # SOCKET_TIMEOUT
        210,  # NETWORK_ERROR
        241,  # MEMORY_LIMIT_EXCEEDED
        242,  # TABLE_IS_READ_ONLY
        999,  # KEEPER_EXCEPTION
    }
)


def clickhouse_code(exc: BaseException) -> int | None:
    """The server error code of a ClickHouse error, or None when it has none."""
    if not isinstance(exc, ClickHouseError):
        return None
    match = _CLICKHOUSE_CODE.search(str(exc))
    return int(match.group(1)) if match else None


def is_fatal(exc: BaseException) -> bool:
    """Whether ``exc`` should stop the worker: its credentials were rejected."""
    return clickhouse_code(exc) == AUTHENTICATION_FAILED


def is_transient(exc: BaseException) -> bool:
    """Whether ``exc`` is a connection or capacity problem rather than one with
    the data being worked on, so retrying later can succeed."""
    if isinstance(exc, OperationalError):
        return True
    return clickhouse_code(exc) in _TRANSIENT_CODES


def error_fields(exc: BaseException | None) -> dict[str, str | int]:
    """Log fields that identify ``exc`` without its message."""
    if exc is None:
        return {"error_type": "unknown"}
    fields: dict[str, str | int] = {"error_type": type(exc).__name__}
    code = clickhouse_code(exc)
    if code is not None:
        fields["clickhouse_code"] = code
    return fields
