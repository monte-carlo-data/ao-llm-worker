"""Every registered provider logs exactly one ``llm_call`` line per backend call.

Attribution is a rule of the provider interface: each backend call goes through
``LLMProvider._attributed_call``. Running every provider through the same cases
catches an adapter, or a new call path, that skips it.
"""

import logging
from types import SimpleNamespace

import anthropic
import httpx
import pytest
from botocore.exceptions import ClientError

from llm_worker.config import BedrockConfig, FoundryConfig, VertexConfig
from llm_worker.contract import ContractRequest
from llm_worker.providers import _PROVIDERS
from llm_worker.providers.bedrock import BedrockProvider
from llm_worker.providers.foundry import FoundryProvider
from llm_worker.providers.vertex import VertexProvider

PROFILE_ARN = "arn:aws:bedrock:us-east-1:000000000000:application-inference-profile/p"
TEMPERATURE_MESSAGE = "`temperature` is deprecated for this model"


def _request(model_id="provider:model-1"):
    return ContractRequest(
        model_id=model_id,
        prompt="hello",
        max_output_tokens=512,
        temperature=0.0,
        tools=[],
        forced_tool=None,
    )


def _bedrock_error(code, message="error"):
    return ClientError({"Error": {"Code": code, "Message": message}}, "Converse")


def _anthropic_error(cls, status, message="err"):
    request = httpx.Request("POST", "https://anthropic.example.com")
    response = httpx.Response(status, request=request)
    return cls(message, response=response, body=None)


def _bedrock_backend(mocker, inference_profiles=None):
    client = mocker.Mock()
    config = BedrockConfig(
        region="us-east-1", inference_profiles=inference_profiles or {}
    )
    return SimpleNamespace(
        provider=BedrockProvider(config, boto_client=client),
        call=client.converse,
        ok=lambda: {"output": {"message": {"content": [{"text": "ok"}]}}},
        failure=lambda: _bedrock_error("ValidationException", "bad input"),
        temperature_rejection=lambda: _bedrock_error(
            "ValidationException", TEMPERATURE_MESSAGE
        ),
        stale_profile=lambda: _bedrock_error("ResourceNotFoundException"),
    )


def _anthropic_backend(provider_class, config):
    def build(mocker):
        client = mocker.Mock()
        return SimpleNamespace(
            provider=provider_class(config, client=client),
            call=client.messages.create,
            ok=lambda: SimpleNamespace(
                content=[SimpleNamespace(type="text", text="ok")],
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            ),
            failure=lambda: _anthropic_error(anthropic.InternalServerError, 500),
            temperature_rejection=lambda: _anthropic_error(
                anthropic.BadRequestError, 400, TEMPERATURE_MESSAGE
            ),
        )

    return build


BACKENDS = {
    "bedrock": _bedrock_backend,
    "vertex": _anthropic_backend(
        VertexProvider, VertexConfig(project="mc-proj", region="us-east5")
    ),
    "foundry": _anthropic_backend(FoundryProvider, FoundryConfig(resource="mc-foundry")),
}


def test_every_registered_provider_is_covered():
    assert set(BACKENDS) == set(_PROVIDERS)


@pytest.fixture(params=list(BACKENDS))
def backend(request, mocker):
    return BACKENDS[request.param](mocker)


def _llm_calls(caplog):
    return [r for r in caplog.records if r.getMessage() == "llm_call"]


def test_a_successful_call_logs_one_line(backend, caplog):
    backend.call.side_effect = [backend.ok()]

    with caplog.at_level(logging.INFO):
        backend.provider.complete(_request())

    (record,) = _llm_calls(caplog)
    assert record.outcome == "success"
    assert backend.call.call_count == 1


def test_a_failing_call_logs_one_line(backend, caplog):
    backend.call.side_effect = [backend.failure()]

    with caplog.at_level(logging.INFO), pytest.raises(Exception):
        backend.provider.complete(_request())

    (record,) = _llm_calls(caplog)
    assert record.outcome == "error"
    assert backend.call.call_count == 1


def test_the_temperature_fallback_logs_each_attempt(backend, caplog):
    backend.call.side_effect = [backend.temperature_rejection(), backend.ok()]

    with caplog.at_level(logging.INFO):
        backend.provider.complete(_request())

    first, second = _llm_calls(caplog)
    assert (first.outcome, first.temperature_sent) == ("error", True)
    assert (second.outcome, second.temperature_sent) == ("success", False)
    assert backend.call.call_count == 2


def test_bedrock_stale_profile_fallback_logs_each_attempt(mocker, caplog):
    backend = _bedrock_backend(mocker, inference_profiles={"model-1": PROFILE_ARN})
    backend.call.side_effect = [backend.stale_profile(), backend.ok()]

    with caplog.at_level(logging.INFO):
        backend.provider.complete(_request())

    first, second = _llm_calls(caplog)
    assert (first.outcome, first.resolved_model) == ("error", PROFILE_ARN)
    assert second.outcome == "success"
    assert not hasattr(second, "resolved_model")
    assert backend.call.call_count == 2
