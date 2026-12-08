"""The chart's schema and grants, vendored in ``tests/chart_schema``, applied to
a test database."""

import re
from pathlib import Path

CHART_SCHEMA_DIR = Path(__file__).parent / "chart_schema"
SCHEMA_FILES = sorted(CHART_SCHEMA_DIR.glob("*.sql"))

# The column a newer schema adds to llm_batches. The tests add it to, or drop it
# from, the vendored chart's schema, so both schemas stay covered whichever one
# the chart has.
ADD_WAIT_COLUMN = (
    "ALTER TABLE {database}.llm_batches ON CLUSTER '{{cluster}}'"
    " ADD COLUMN IF NOT EXISTS max_wait_seconds Nullable(UInt32)"
)
DROP_WAIT_COLUMN = (
    "ALTER TABLE {database}.llm_batches ON CLUSTER '{{cluster}}'"
    " DROP COLUMN IF EXISTS max_wait_seconds"
)


# The schemas the ClickHouse tests run on, by name: whether each has
# llm_batches.max_wait_seconds.
SCHEMAS = {
    # An older chart's schema, without the column.
    "without_wait": False,
    # A newer schema with the column.
    "with_wait": True,
}


def schema_statements(database: str, *, with_wait_column: bool) -> list[str]:
    """The statements that build the worker's tables in ``database``."""
    statements = [
        path.read_text().strip().rstrip(";").replace("otel_traces.", f"{database}.")
        for path in SCHEMA_FILES
    ]
    wait_column = ADD_WAIT_COLUMN if with_wait_column else DROP_WAIT_COLUMN
    statements.append(wait_column.format(database=database))
    return statements


_ROLE = re.compile(r"^(\w+):\s*$")
_TABLE = re.compile(r"^\s+(\w+):\s*\[(.*)\]\s*$")


def load_grants() -> dict[str, dict[str, list[str]]]:
    """``grants.yaml`` as role -> table -> privileges."""
    grants: dict[str, dict[str, list[str]]] = {}
    role = None
    for line in (CHART_SCHEMA_DIR / "grants.yaml").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if match := _ROLE.match(line):
            role = match.group(1)
            grants[role] = {}
        elif (match := _TABLE.match(line)) and role is not None:
            grants[role][match.group(1)] = [
                p.strip() for p in match.group(2).split(",") if p.strip()
            ]
        else:
            raise ValueError(f"unexpected line in grants.yaml: {line!r}")
    return grants


def worker_grant_statements(database: str, user: str) -> list[str]:
    """The chart's grants for the worker role, on ``database``, to ``user``."""
    return [
        f"GRANT {', '.join(privileges)} ON {database}.{table} TO {user}"
        for table, privileges in load_grants()["llm_worker"].items()
    ]
