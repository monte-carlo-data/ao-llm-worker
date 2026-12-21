import json
import logging
import os
from dataclasses import dataclass, field
from typing import ClassVar

from llm_worker.contract import resolve_model_ref

logger = logging.getLogger(__name__)

DEFAULT_MAX_WORKERS = 20
DEFAULT_THROTTLE_PAUSE_MIN_SECONDS = 1.0
DEFAULT_THROTTLE_PAUSE_MAX_SECONDS = 60.0
DEFAULT_THROTTLE_MAX_ROW_AGE_SECONDS = 600
# How long past a batch's deadline the worker waits before closing it out. Readers
# can poll a little past the wait they record.
DEFAULT_DEADLINE_GRACE_SECONDS = 120
# One attempt, so a throttle reaches the executor's per-model pause at once
# instead of after botocore's retries. The executor retries other transient
# errors itself (RETRY_MAX_ATTEMPTS).
DEFAULT_BEDROCK_MAX_ATTEMPTS = 1
# The same for the Anthropic client on Vertex and Foundry.
DEFAULT_ANTHROPIC_MAX_ATTEMPTS = 1


@dataclass(frozen=True)
class ClickHouseConfig:
    host: str
    port: int
    user: str
    password: str
    ca_cert: str


# Each provider config carries its own identity — the LLM_PROVIDER name and the
# cloud platform it runs on (kept 1:1 with the per-cloud image variants; see
# Dockerfile ARG CLOUD). `provider`/`cloud` are ClassVars (not init fields), so
# the config's *type* is the single source of truth for which provider it is —
# there is no separate discriminator string to keep in sync.
@dataclass(frozen=True)
class BedrockConfig:
    provider: ClassVar[str] = "bedrock"
    cloud: ClassVar[str] = "aws"
    region: str
    # model_id -> Bedrock application-inference-profile ARN, for cost
    # attribution. Optional; an unmapped model_id is invoked as-is. Bedrock-only
    # because inference profiles are AWS's own per-call cost-attribution handle;
    # Vertex/Foundry attribute spend by GCP project / Azure resource instead.
    inference_profiles: dict[str, str] = field(default_factory=dict)
    # Attempts botocore makes for one call, the first included. Its retries happen
    # inside the call, before the executor sees a throttle or an error.
    max_attempts: int = DEFAULT_BEDROCK_MAX_ATTEMPTS


@dataclass(frozen=True)
class VertexConfig:
    provider: ClassVar[str] = "vertex"
    cloud: ClassVar[str] = "gcp"
    project: str
    region: str
    # Per-request timeout (seconds) for the Anthropic client. Bounds a hung/slow
    # upstream request so it fails fast (→ retry → failed row) instead of blocking
    # the whole batch forever.
    timeout: float = 120.0
    # Attempts the Anthropic client makes for one call, the first included. Like
    # BedrockConfig.max_attempts, its retries happen inside the call.
    max_attempts: int = DEFAULT_ANTHROPIC_MAX_ATTEMPTS


@dataclass(frozen=True)
class FoundryConfig:
    provider: ClassVar[str] = "foundry"
    cloud: ClassVar[str] = "azure"
    resource: str
    # See VertexConfig.timeout and VertexConfig.max_attempts.
    timeout: float = 120.0
    max_attempts: int = DEFAULT_ANTHROPIC_MAX_ATTEMPTS


# The one provider config for this deployment — exactly one variant, so illegal
# states (no provider, or two providers at once) are unrepresentable.
ProviderConfig = BedrockConfig | VertexConfig | FoundryConfig


@dataclass(frozen=True)
class ServiceConfig:
    clickhouse: ClickHouseConfig
    max_workers: int
    retry_max_attempts: int
    retry_max_backoff: int
    poll_interval: float
    pending_batch_limit: int
    batch_page_size: int
    # See llm_worker.throttle for how the pause grows.
    throttle_pause_min_seconds: float
    throttle_pause_max_seconds: float
    # See BatchExecutor for how the row-age limit applies.
    throttle_max_row_age_seconds: int
    deadline_grace_seconds: int = DEFAULT_DEADLINE_GRACE_SECONDS
    # The one database to serve, from CH_DATABASE. None serves every database
    # discovery finds.
    database: str | None = None


def _parse_env_int(name: str, default: str, *, min_val: int = 1) -> int:
    raw = os.environ.get(name, default)
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not a valid integer") from None
    if value < min_val:
        raise ValueError(f"{name}={value} must be >= {min_val}")
    return value


def _parse_env_float(name: str, default: str, *, min_val: float = 0.1) -> float:
    raw = os.environ.get(name, default)
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not a valid number") from None
    if value < min_val:
        raise ValueError(f"{name}={value} must be >= {min_val}")
    return value


def _require_env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise ValueError(f"{name} is required for the selected LLM_PROVIDER")
    return value


def _parse_env_json_str_map(name: str) -> dict[str, str]:
    """Parse `name` as a flat JSON object of string to string, skipping (and
    logging) any entry whose value isn't a non-empty string starting with
    "arn:" rather than failing the whole map."""
    raw = os.environ.get(name) or "{}"
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        raise ValueError(f"{name}={raw!r} is not valid JSON") from None
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    result: dict[str, str] = {}
    for key, entry in value.items():
        if not isinstance(entry, str) or not entry.startswith("arn:"):
            logger.warning(
                "config_json_map_entry_invalid", extra={"env_var": name, "key": key}
            )
            continue
        result[key] = entry
    return result


# Env-config loaders, one per provider. Referenced by the provider registry in
# providers/__init__.py (the single source of truth for provider dispatch), which
# maps each LLM_PROVIDER name to its loader and adapter factory.
def load_bedrock_config() -> BedrockConfig:
    # Bedrock's timeouts are handled by botocore (bounded by default), so the
    # Anthropic-client request timeout doesn't apply here.
    raw_profiles = _parse_env_json_str_map("BEDROCK_INFERENCE_PROFILES")
    # Keys go through the same mc:/provider: stripping as an invoked model_id,
    # so a deployer who copies a row's model_id verbatim still gets a match
    # instead of a silent no-op.
    inference_profiles = {
        resolve_model_ref(model_ref): arn for model_ref, arn in raw_profiles.items()
    }
    return BedrockConfig(
        region=os.environ.get("AWS_REGION", "us-east-1"),
        inference_profiles=inference_profiles,
        max_attempts=_parse_env_int(
            "BEDROCK_MAX_ATTEMPTS", str(DEFAULT_BEDROCK_MAX_ATTEMPTS)
        ),
    )


def load_vertex_config() -> VertexConfig:
    return VertexConfig(
        project=_require_env("ANTHROPIC_VERTEX_PROJECT_ID"),
        region=os.environ.get("CLOUD_ML_REGION", "global"),
        # Anthropic-client providers (Vertex/Foundry) share one request timeout
        # and one attempts setting.
        timeout=_parse_env_float("LLM_REQUEST_TIMEOUT_SECONDS", "120"),
        max_attempts=_anthropic_max_attempts(),
    )


def load_foundry_config() -> FoundryConfig:
    return FoundryConfig(
        resource=_require_env("ANTHROPIC_FOUNDRY_RESOURCE"),
        timeout=_parse_env_float("LLM_REQUEST_TIMEOUT_SECONDS", "120"),
        max_attempts=_anthropic_max_attempts(),
    )


def _anthropic_max_attempts() -> int:
    return _parse_env_int("ANTHROPIC_MAX_ATTEMPTS", str(DEFAULT_ANTHROPIC_MAX_ATTEMPTS))


def load_config() -> ServiceConfig:
    """Read the service settings from the environment. Called once at startup."""
    # Provider-agnostic: config is a leaf module. The composition root (main.run)
    # resolves the provider config and adapter via the providers registry, keeping
    # the dependency one-directional (providers -> config).
    pause_min = _parse_env_float(
        "THROTTLE_PAUSE_MIN_SECONDS", str(DEFAULT_THROTTLE_PAUSE_MIN_SECONDS)
    )
    pause_max = _parse_env_float(
        "THROTTLE_PAUSE_MAX_SECONDS", str(DEFAULT_THROTTLE_PAUSE_MAX_SECONDS)
    )
    if pause_max < pause_min:
        raise ValueError(
            f"THROTTLE_PAUSE_MAX_SECONDS={pause_max} must be >= "
            f"THROTTLE_PAUSE_MIN_SECONDS={pause_min}"
        )
    max_row_age = _parse_env_int(
        "THROTTLE_MAX_ROW_AGE_SECONDS", str(DEFAULT_THROTTLE_MAX_ROW_AGE_SECONDS)
    )
    # A throttled row fails once its age plus the max pause reaches the limit,
    # so a limit at or below the max pause would fail every throttled row.
    if max_row_age <= pause_max:
        raise ValueError(
            f"THROTTLE_MAX_ROW_AGE_SECONDS={max_row_age} must be > "
            f"THROTTLE_PAUSE_MAX_SECONDS={pause_max}"
        )
    return ServiceConfig(
        clickhouse=ClickHouseConfig(
            host=os.environ.get("CH_HOST", "localhost"),
            port=_parse_env_int("CH_PORT", "8123"),
            user=os.environ.get("CH_USER", "default"),
            password=os.environ.get("CH_PASSWORD", ""),
            ca_cert=os.environ.get("CH_CA_CERT", ""),
        ),
        max_workers=_parse_env_int("MAX_WORKERS", str(DEFAULT_MAX_WORKERS)),
        retry_max_attempts=_parse_env_int("RETRY_MAX_ATTEMPTS", "5"),
        retry_max_backoff=_parse_env_int("RETRY_MAX_BACKOFF", "30"),
        poll_interval=_parse_env_float("POLL_INTERVAL", "10"),
        pending_batch_limit=_parse_env_int("PENDING_BATCH_LIMIT", "100"),
        batch_page_size=_parse_env_int("BATCH_PAGE_SIZE", "100"),
        throttle_pause_min_seconds=pause_min,
        throttle_pause_max_seconds=pause_max,
        throttle_max_row_age_seconds=max_row_age,
        deadline_grace_seconds=_parse_env_int(
            "DEADLINE_GRACE_SECONDS", str(DEFAULT_DEADLINE_GRACE_SECONDS), min_val=0
        ),
        database=os.environ.get("CH_DATABASE") or None,
    )
