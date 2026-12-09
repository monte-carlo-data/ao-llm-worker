"""The vendored chart schema matches the chart's manifest."""

import hashlib

from tests.schema_helpers import CHART_SCHEMA_DIR, SCHEMA_FILES, load_grants


def _manifest() -> dict[str, str]:
    entries = {}
    for line in (CHART_SCHEMA_DIR / "MANIFEST.sha256").read_text().splitlines():
        if line and not line.startswith("#"):
            digest, name = line.split()
            entries[name] = digest
    return entries


def test_every_vendored_file_matches_the_manifest():
    manifest = _manifest()
    vendored = [*SCHEMA_FILES, CHART_SCHEMA_DIR / "grants.yaml"]

    for path in vendored:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[path.name], path.name


def test_every_worker_table_file_in_the_manifest_is_vendored():
    # A re-pin that copies the manifest but misses a file would otherwise leave
    # the tests running against an older schema without failing.
    vendored = {path.name for path in SCHEMA_FILES}
    worker_files = {name for name in _manifest() if "llm_" in name}

    assert worker_files <= vendored, sorted(worker_files - vendored)


def test_the_worker_tables_are_vendored():
    names = {path.name for path in SCHEMA_FILES}

    for table in ("llm_inputs", "llm_results", "llm_batches", "llm_worker_info"):
        assert any(table in name for name in names), table


def test_the_worker_role_grants_its_four_tables():
    assert load_grants()["llm_worker"] == {
        "llm_batches": ["SELECT", "INSERT"],
        "llm_inputs": ["SELECT"],
        "llm_results": ["SELECT", "INSERT"],
        "llm_worker_info": ["SELECT", "INSERT"],
    }
