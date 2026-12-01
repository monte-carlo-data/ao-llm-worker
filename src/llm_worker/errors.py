"""Content-free descriptions of exceptions, for logs.

An exception's message can echo prompt text, model output, or SQL with row data,
so logs name an exception by its type and, for a ClickHouse server error, its
numeric code. The full text is still written to ``llm_results.error`` in the
tenant's own database.
"""

import re

from clickhouse_connect.driver.exceptions import ClickHouseError

_CLICKHOUSE_CODE = re.compile(r"Received ClickHouse exception, code: (\d+)")


def error_fields(exc: BaseException | None) -> dict[str, str | int]:
    """Log fields that identify ``exc`` without its message."""
    if exc is None:
        return {"error_type": "unknown"}
    fields: dict[str, str | int] = {"error_type": type(exc).__name__}
    if isinstance(exc, ClickHouseError):
        match = _CLICKHOUSE_CODE.search(str(exc))
        if match:
            fields["clickhouse_code"] = int(match.group(1))
    return fields
