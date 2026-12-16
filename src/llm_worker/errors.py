"""Classifies exceptions (fatal, transient) and describes them for logs.

The descriptions leave out the exception's content.

An exception's message can echo prompt text, model output, or SQL with row data,
so logs name an exception by its type and, for a ClickHouse server error, its
numeric code. The one exception is a provider's access error, whose message is
about the worker's own credentials (see the executor).

A provider's message is about the request, so it belongs in the tenant's own
``llm_results.error``, but it can also carry the worker's infrastructure: ARNs,
account IDs, endpoints, cloud project paths. :func:`redact_infrastructure`
removes those before it's stored.
"""

import re
from collections.abc import Iterable

from clickhouse_connect.driver.exceptions import ClickHouseError, OperationalError

_CLICKHOUSE_CODE = re.compile(r"Received ClickHouse exception, code: (\d+)")

# Longest provider message stored on a row, after redaction.
MAX_PUBLIC_MESSAGE_LENGTH = 500

# Applied in order: ARNs and URLs first, since they contain the later patterns.
_REDACTIONS = (
    # Plain or URL-encoded (botocore puts the model id in the endpoint URL).
    (re.compile(r"arn(?::|%3A)aws[\w-]*(?::|%3A)[^\s\"'`()<>\[\]{}]*", re.I), "<arn>"),
    (re.compile(r"https?://[^\s\"'`()<>\[\]{}]+", re.I), "<url>"),
    (
        re.compile(
            r"[\w.-]+\.(?:amazonaws\.com|googleapis\.com|azure\.com|azure\.net)\b",
            re.I,
        ),
        "<host>",
    ),
    (re.compile(r"[\w.+-]+@[\w.-]+\.gserviceaccount\.com", re.I), "<service-account>"),
    # A GCP project number named as such; one in a path is caught below.
    (
        re.compile(r"(\bproject(?:[ _-]?(?:number|id))?[\s:=`'\"]+)\d{6,}", re.I),
        r"\1<redacted>",
    ),
    # GCP project and Azure resource ids.
    (
        re.compile(r"\b(projects|subscriptions|resourceGroups|accounts)/[^/\s\"'`]+"),
        r"\1/<redacted>",
    ),
    (re.compile(r"(?<!\d)\d{12}(?!\d)"), "<account-id>"),
)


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


def redact_infrastructure(message: str, names: Iterable[str] = ()) -> str:
    """``message`` without the worker's infrastructure details, truncated to
    :data:`MAX_PUBLIC_MESSAGE_LENGTH`.

    ``names`` are identifiers from the worker's config, such as its GCP project or
    Azure resource, removed wherever they appear, in any case.
    """
    for name in sorted(filter(None, names), key=len, reverse=True):
        message = re.sub(re.escape(name), "<redacted>", message, flags=re.I)
    for pattern, replacement in _REDACTIONS:
        message = pattern.sub(replacement, message)
    if len(message) > MAX_PUBLIC_MESSAGE_LENGTH:
        message = message[: MAX_PUBLIC_MESSAGE_LENGTH - 3] + "..."
    return message
