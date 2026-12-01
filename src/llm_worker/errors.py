"""Content-free descriptions of exceptions, for logs.

An exception's message can echo prompt text, model output, or SQL with row data,
so logs name an exception by its type and, for a ClickHouse server error, its
numeric code. The full text is still written to ``llm_results.error`` in the
tenant's own database.
"""

import re

from clickhouse_connect.driver.exceptions import ClickHouseError

_CLICKHOUSE_CODE = re.compile(r"Received ClickHouse exception, code: (\d+)")


# ClickHouse server error codes the worker acts on.
ACCESS_DENIED = 497
AUTHENTICATION_FAILED = 516


def clickhouse_code(exc: BaseException) -> int | None:
    """The server error code of a ClickHouse error, or None when it has none."""
    if not isinstance(exc, ClickHouseError):
        return None
    match = _CLICKHOUSE_CODE.search(str(exc))
    return int(match.group(1)) if match else None


def error_fields(exc: BaseException | None) -> dict[str, str | int]:
    """Log fields that identify ``exc`` without its message."""
    if exc is None:
        return {"error_type": "unknown"}
    fields: dict[str, str | int] = {"error_type": type(exc).__name__}
    code = clickhouse_code(exc)
    if code is not None:
        fields["clickhouse_code"] = code
    return fields
