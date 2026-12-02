"""JSON log formatter that nests caller-supplied `extra` fields under `mcd`."""

import json
import logging
import sys
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone

_STDLIB_LOGRECORD_ATTRS = {
    "args",
    "asctime",
    "created",
    "exc_info",
    "exc_text",
    "filename",
    "funcName",
    "levelname",
    "levelno",
    "lineno",
    "message",
    "module",
    "msecs",
    "msg",
    "name",
    "pathname",
    "process",
    "processName",
    "relativeCreated",
    "stack_info",
    "taskName",
    "thread",
    "threadName",
}


# The tenant database the current work is for, added to every log record.
_DATABASE: ContextVar[str | None] = ContextVar("log_database", default=None)


@contextmanager
def database_log_context(database: str | None) -> Iterator[None]:
    """Add ``database`` to every log record written inside the block."""
    token = _DATABASE.set(database)
    try:
        yield
    finally:
        _DATABASE.reset(token)


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }

        mcd = {
            k: v for k, v in record.__dict__.items() if k not in _STDLIB_LOGRECORD_ATTRS
        }
        database = _DATABASE.get()
        if database is not None:
            mcd.setdefault("database", database)
        if mcd:
            payload["mcd"] = mcd

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)

    def formatException(self, ei) -> str:
        """Render a traceback with each exception's type and frames, but not its
        message, which can echo prompt text, model output, or SQL with row data."""
        _, exc, _ = ei
        if exc is None:
            return ""
        chain: list[BaseException] = []
        current: BaseException | None = exc
        while current is not None and all(current is not seen for seen in chain):
            chain.append(current)
            current = current.__cause__ or (
                None if current.__suppress_context__ else current.__context__
            )
        parts: list[str] = []
        for link in reversed(chain):
            parts.append("Traceback (most recent call last):\n")
            parts.extend(traceback.format_tb(link.__traceback__))
            parts.append(f"{type(link).__module__}.{type(link).__qualname__}\n")
        return "".join(parts).rstrip("\n")


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
