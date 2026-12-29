"""Classifies exceptions (fatal, transient), describes them for logs, and redacts
provider messages stored on rows.

The descriptions leave out the exception's content.

An exception's message can echo prompt text, model output, or SQL with row data,
so logs name an exception by its type and, for a ClickHouse server error, its
numeric code. The exceptions are a provider's access or configuration error, and a
failure to get the worker's credentials, whose messages the executor logs whole.

When a provider says a row's request was invalid, its message is stored in the
tenant's own ``llm_results.error``, but it can carry the worker's infrastructure:
ARNs, account IDs, endpoints, cloud project paths. :func:`redact_infrastructure`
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
    # Plain, URL-encoded (botocore puts the model id in the endpoint URL), or
    # double-encoded (a signature error's canonical request).
    (
        re.compile(
            r"arn(?::|%3A|%253A)aws[\w-]*(?::|%3A|%253A)[^\s\"'`()<>\[\]{}]*", re.I
        ),
        "<arn>",
    ),
    (re.compile(r"https?://[^\s\"'`()<>\[\]{}]+", re.I), "<url>"),
    (
        re.compile(
            r"[\w.-]+\.(?:amazonaws\.com|googleapis\.com|azure\.com|azure\.net"
            r"|azure\.us|azure\.cn|svc\.id\.goog)\b",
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
    # GCP project and Azure resource ids, in any case.
    (
        re.compile(
            r"\b(projects|subscriptions|resourceGroups|accounts)/[^/\s\"'`]+", re.I
        ),
        r"\1/<redacted>",
    ),
    # AWS access key ids. Before the account-id rule, which would take a 12-digit
    # run inside one.
    (re.compile(r"\b(?:AKIA|ASIA|AROA|AIDA)[A-Z0-9]{16}\b"), "<access-key-id>"),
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
    Azure resource, removed in any case after the patterns. A name is removed unless
    a letter, digit or hyphen touches it on either side, so ``_`` and ``.`` don't
    protect it (``acme_quota`` loses ``acme``) and ``acme-ai-deployment`` keeps
    ``acme-ai``. Text ending in ``2F`` or ``3A`` right before a name also counts as a
    separator, which covers ``%2F``, ``%3A`` and their double encodings; other
    encoded bytes don't, so ``%40acme`` keeps ``acme``. A name that is itself an
    ordinary word, such as ``prompt``, is removed wherever it stands as that word:
    ``prompt_caching`` loses it, ``prompts`` doesn't.
    """
    for pattern, replacement in _REDACTIONS:
        message = pattern.sub(replacement, message)
    for name in sorted(filter(None, names), key=len, reverse=True):
        message = re.sub(
            # A percent-encoded separator (%2F, %3A, or double-encoded %252F)
            # ends in an alphanumeric, so it counts as a boundary too.
            r"(?:(?<=2F)|(?<=3A)|(?<![A-Za-z0-9-]))"
            + re.escape(name)
            + r"(?![A-Za-z0-9-])",
            "<redacted>",
            message,
            flags=re.I,
        )
    if len(message) > MAX_PUBLIC_MESSAGE_LENGTH:
        message = message[: MAX_PUBLIC_MESSAGE_LENGTH - 3] + "..."
    return message
