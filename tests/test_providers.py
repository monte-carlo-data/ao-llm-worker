import sys

import pytest

from llm_worker.config import BedrockConfig, FoundryConfig, VertexConfig
from llm_worker.providers import create_provider, load_provider_config
from llm_worker.providers.bedrock import BedrockProvider


# --- load_provider_config: env-config resolution + dispatch ---
def test_load_provider_config_default_bedrock(monkeypatch):
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("BEDROCK_INFERENCE_PROFILES", raising=False)
    monkeypatch.delenv("BEDROCK_MAX_ATTEMPTS", raising=False)
    cfg = load_provider_config("bedrock")
    assert isinstance(cfg, BedrockConfig)
    assert cfg.provider == "bedrock"
    assert cfg.cloud == "aws"
    assert cfg.region == "us-east-1"
    assert cfg.inference_profiles == {}
    assert cfg.max_attempts == 1


def test_bedrock_max_attempts_from_env(monkeypatch):
    monkeypatch.setenv("BEDROCK_MAX_ATTEMPTS", "5")
    assert load_provider_config("bedrock").max_attempts == 5


@pytest.mark.parametrize("raw", ["0", "-1", "two"])
def test_bedrock_max_attempts_rejects_invalid(monkeypatch, raw):
    monkeypatch.setenv("BEDROCK_MAX_ATTEMPTS", raw)
    with pytest.raises(ValueError, match="BEDROCK_MAX_ATTEMPTS"):
        load_provider_config("bedrock")


def test_bedrock_region_from_env(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    assert load_provider_config("bedrock").region == "us-west-2"


def test_bedrock_inference_profiles_from_env(monkeypatch):
    arn = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
    monkeypatch.setenv(
        "BEDROCK_INFERENCE_PROFILES",
        f'{{"us.anthropic.claude-sonnet-5": "{arn}"}}',
    )
    cfg = load_provider_config("bedrock")
    assert cfg.inference_profiles == {"us.anthropic.claude-sonnet-5": arn}


def test_bedrock_inference_profiles_key_prefix_is_stripped(monkeypatch):
    """A key copied verbatim from a row's model_id (e.g. "provider:...") must
    still match, so it normalizes the same way an invoked model_id does."""
    arn = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
    monkeypatch.setenv(
        "BEDROCK_INFERENCE_PROFILES",
        f'{{"provider:us.anthropic.claude-sonnet-5": "{arn}"}}',
    )
    cfg = load_provider_config("bedrock")
    assert cfg.inference_profiles == {"us.anthropic.claude-sonnet-5": arn}


def test_bedrock_inference_profiles_empty_string_is_treated_as_unset(monkeypatch):
    monkeypatch.setenv("BEDROCK_INFERENCE_PROFILES", "")
    assert load_provider_config("bedrock").inference_profiles == {}


def test_bedrock_inference_profiles_skips_invalid_entries(monkeypatch):
    arn = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
    monkeypatch.setenv(
        "BEDROCK_INFERENCE_PROFILES",
        f'{{"bad-model": 1, "good-model": "{arn}"}}',
    )
    cfg = load_provider_config("bedrock")
    assert cfg.inference_profiles == {"good-model": arn}


@pytest.mark.parametrize("raw", ["not json", "[]", '{1: "arn"}'])
def test_bedrock_inference_profiles_rejects_malformed_env(monkeypatch, raw):
    monkeypatch.setenv("BEDROCK_INFERENCE_PROFILES", raw)
    with pytest.raises(ValueError):
        load_provider_config("bedrock")


def test_load_vertex_config(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "mc-proj")
    monkeypatch.setenv("CLOUD_ML_REGION", "us-east5")
    monkeypatch.delenv("ANTHROPIC_MAX_ATTEMPTS", raising=False)
    cfg = load_provider_config("vertex")
    assert isinstance(cfg, VertexConfig)
    assert cfg.cloud == "gcp"
    assert cfg.project == "mc-proj"
    assert cfg.region == "us-east5"
    assert cfg.timeout == 120.0
    assert cfg.max_attempts == 1


def test_vertex_region_defaults_to_global(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "mc-proj")
    monkeypatch.delenv("CLOUD_ML_REGION", raising=False)
    assert load_provider_config("vertex").region == "global"


def test_load_foundry_config(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "mc-foundry")
    monkeypatch.delenv("ANTHROPIC_MAX_ATTEMPTS", raising=False)
    cfg = load_provider_config("foundry")
    assert isinstance(cfg, FoundryConfig)
    assert cfg.cloud == "azure"
    assert cfg.resource == "mc-foundry"
    assert cfg.timeout == 120.0
    assert cfg.max_attempts == 1


@pytest.mark.parametrize("provider", ["vertex", "foundry"])
def test_anthropic_max_attempts_from_env(monkeypatch, provider):
    monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "mc-proj")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "mc-foundry")
    monkeypatch.setenv("ANTHROPIC_MAX_ATTEMPTS", "3")
    assert load_provider_config(provider).max_attempts == 3


@pytest.mark.parametrize("raw", ["0", "-1", "two"])
def test_anthropic_max_attempts_rejects_invalid(monkeypatch, raw):
    monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "mc-proj")
    monkeypatch.setenv("ANTHROPIC_MAX_ATTEMPTS", raw)
    with pytest.raises(ValueError, match="ANTHROPIC_MAX_ATTEMPTS"):
        load_provider_config("vertex")


def test_request_timeout_override(monkeypatch):
    # A bounded per-request timeout on the Anthropic (Foundry/Vertex) client keeps a
    # hung upstream request from wedging the whole batch (it raises APITimeoutError →
    # retried → failed row instead of blocking forever). Configurable per deployment.
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "mc-foundry")
    monkeypatch.setenv("LLM_REQUEST_TIMEOUT_SECONDS", "45")
    assert load_provider_config("foundry").timeout == 45.0


def test_vertex_missing_env_raises(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
    with pytest.raises(ValueError, match="ANTHROPIC_VERTEX_PROJECT_ID is required"):
        load_provider_config("vertex")


def test_foundry_missing_env_raises(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_RESOURCE", raising=False)
    with pytest.raises(ValueError, match="ANTHROPIC_FOUNDRY_RESOURCE is required"):
        load_provider_config("foundry")


def test_unknown_provider_raises():
    with pytest.raises(ValueError, match="not supported"):
        load_provider_config("nonexistent_provider")


# --- create_provider: adapter construction from a resolved config ---
def test_creates_bedrock_provider():
    provider = create_provider(load_provider_config("bedrock"), max_concurrency=20)
    assert isinstance(provider, BedrockProvider)


def test_bedrock_pool_is_sized_to_max_concurrency(mocker):
    boto_client = mocker.patch("llm_worker.providers.bedrock.boto3.client")

    create_provider(load_provider_config("bedrock"), max_concurrency=37)

    assert boto_client.call_args.kwargs["config"].max_pool_connections == 37


def test_bedrock_path_does_not_import_vertex_module(monkeypatch):
    # Use monkeypatch.delitem (not a bare sys.modules.pop) so the original module is
    # restored on teardown — otherwise the module stays absent and a later
    # mocker.patch("...vertex.<sym>") re-imports a fresh copy, leaving that patch out
    # of sync with symbols imported from the original module at collection time.
    monkeypatch.delitem(sys.modules, "llm_worker.providers.vertex", raising=False)
    create_provider(load_provider_config("bedrock"), max_concurrency=20)
    assert "llm_worker.providers.vertex" not in sys.modules


def test_vertex_selection_fails_fast_when_sdk_unavailable(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "mc-proj")
    provider_config = load_provider_config("vertex")
    # Simulate the adapter/SDK being absent (e.g. running on the aws image).
    monkeypatch.setitem(sys.modules, "llm_worker.providers.vertex", None)

    with pytest.raises(RuntimeError, match="gcp image variant"):
        create_provider(provider_config, max_concurrency=20)


def test_foundry_selection_fails_fast_when_sdk_unavailable(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "mc-foundry")
    provider_config = load_provider_config("foundry")
    # Simulate the adapter/SDK being absent (e.g. running on the aws image).
    monkeypatch.setitem(sys.modules, "llm_worker.providers.foundry", None)

    with pytest.raises(RuntimeError, match="azure image variant"):
        create_provider(provider_config, max_concurrency=20)


def test_creates_foundry_provider(monkeypatch, mocker):
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_RESOURCE", "mc-foundry")
    # Patch client construction so no real Azure credentials are required.
    mocker.patch(
        "llm_worker.providers.foundry.FoundryProvider._build_client",
        return_value=mocker.Mock(),
    )
    from llm_worker.providers.foundry import FoundryProvider

    provider = create_provider(load_provider_config("foundry"), max_concurrency=20)
    assert isinstance(provider, FoundryProvider)


def test_creates_vertex_provider(monkeypatch, mocker):
    monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "mc-proj")
    # Patch the SDK client so no real GCP credentials are required (VertexProvider
    # constructs AnthropicVertex directly, so patch at the adapter module).
    mocker.patch(
        "llm_worker.providers.vertex.AnthropicVertex", return_value=mocker.Mock()
    )
    from llm_worker.providers.vertex import VertexProvider

    provider = create_provider(load_provider_config("vertex"), max_concurrency=20)
    assert isinstance(provider, VertexProvider)
