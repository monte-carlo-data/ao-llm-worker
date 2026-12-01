"""The tenant database, batch and row a model call is for.

The executor sets it around each row's calls, inside the pool thread that makes
them, so a provider can attribute every backend call it logs.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True)
class CallContext:
    database: str | None
    batch_id: str
    row_id: str


_CURRENT: ContextVar[CallContext | None] = ContextVar("llm_call_context", default=None)


@contextmanager
def call_context(context: CallContext) -> Iterator[None]:
    token = _CURRENT.set(context)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def call_log_fields() -> dict[str, str | None]:
    """Log fields naming the current call's database, batch and row; empty
    outside a call context."""
    context = _CURRENT.get()
    if context is None:
        return {}
    return {
        "database": context.database,
        "batch_id": context.batch_id,
        "row_id": context.row_id,
    }
