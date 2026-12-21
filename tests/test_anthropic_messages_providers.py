"""Shared suite for the Anthropic Messages API adapters (Vertex and Foundry).

Both are thin subclasses of ``AnthropicMessagesProvider`` — request/response
translation, error classification, and the temperature-fallback state machine are
identical; only client construction differs (covered per-adapter in
``test_vertex.py`` / ``test_foundry.py``). This suite runs the shared behavior
against both, parametrized on the ``backend`` fixture, so the two can't drift.
"""

import logging
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from llm_worker.config import FoundryConfig, VertexConfig
from llm_worker.contract import ContractRequest, OutputFormat, Tool
from llm_worker.providers.base import ErrorDisposition
from llm_worker.providers.foundry import FoundryProvider
from llm_worker.providers.vertex import VertexProvider


def _make_vertex(client):
    return VertexProvider(VertexConfig(project="mc-proj", region="us-east5"), client=client)


def _make_foundry(client):
    # Passing a client skips _build_client, so Azure credentials are never used.
    return FoundryProvider(FoundryConfig(resource="mc-foundry"), client=client)


@pytest.fixture(
    params=[
        ("vertex", _make_vertex, "provider:claude-sonnet-4-5@20250929", "claude-sonnet-4-5@20250929"),
        ("foundry", _make_foundry, "provider:claude-sonnet-4-5", "claude-sonnet-4-5"),
    ],
    ids=["vertex", "foundry"],
)
def backend(request):
    name, make, model_ref, resolved = request.param
    return SimpleNamespace(name=name, make=make, model_ref=model_ref, resolved=resolved)


def _req(backend, *, prompt="hello", max_output_tokens=512, temperature=0.0, tools=None,
         forced_tool=None, model_id=None):
    return ContractRequest(
        model_id=model_id or backend.model_ref,
        prompt=prompt,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        tools=tools or [],
        forced_tool=forced_tool,
    )


def _text_block(text):
    return SimpleNamespace(type="text", text=text)


def _tool_use_block(name, tool_input):
    return SimpleNamespace(type="tool_use", name=name, input=tool_input)


def _response(blocks, input_tokens=0, output_tokens=0):
    usage = SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)
    return SimpleNamespace(content=blocks, usage=usage)


def _status_error(cls, status, message="err"):
    request = httpx.Request("POST", "https://anthropic.example.com")
    response = httpx.Response(status, request=request)
    return cls(message, response=response, body=None)


class TestComplete:
    def test_text_response(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.return_value = _response(
            [_text_block("done")], input_tokens=3, output_tokens=4
        )

        response = backend.make(client).complete(_req(backend))

        assert response.output == {"output_text": "done"}
        assert response.input_tokens == 3
        assert response.output_tokens == 4

    def test_tool_use_response(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.return_value = _response(
            [_tool_use_block("classify", {"cat": "err"})]
        )

        response = backend.make(client).complete(
            _req(backend, tools=[Tool("classify", "d", {})], forced_tool="classify")
        )

        assert response.output == {"output_text": "", "tool_uses": [{"cat": "err"}]}

    def test_omits_tool_uses_when_none(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.return_value = _response([_text_block("text only")])

        response = backend.make(client).complete(_req(backend))

        assert response.output == {"output_text": "text only"}

    def test_sends_resolved_model_id(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.return_value = _response([_text_block("ok")])

        backend.make(client).complete(_req(backend))

        assert client.messages.create.call_args.kwargs["model"] == backend.resolved

    def test_sends_max_tokens_and_temperature(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.return_value = _response([_text_block("ok")])

        backend.make(client).complete(_req(backend, max_output_tokens=256, temperature=0.0))

        kwargs = client.messages.create.call_args.kwargs
        assert kwargs["max_tokens"] == 256
        assert kwargs["temperature"] == 0.0

    def test_translates_tools_to_anthropic_shape(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.return_value = _response([_text_block("ok")])

        backend.make(client).complete(
            _req(
                backend,
                tools=[Tool("classify", "Classify", {"type": "object"})],
                forced_tool="classify",
            )
        )

        kwargs = client.messages.create.call_args.kwargs
        assert kwargs["tools"] == [
            {
                "name": "classify",
                "description": "Classify",
                "input_schema": {"type": "object"},
            }
        ]
        assert kwargs["tool_choice"] == {"type": "tool", "name": "classify"}


class TestTemperatureFallback:
    """Some models (e.g. Claude Opus 4.8) reject a custom temperature with
    'temperature is deprecated for this model'. The shared adapter learns this
    per-model and retries once without temperature."""

    @staticmethod
    def _reject():
        return _status_error(
            anthropic.BadRequestError,
            400,
            message="temperature is deprecated for this model",
        )

    def test_retries_without_temperature_on_rejection(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.side_effect = [
            self._reject(),
            _response([_text_block("ok")]),
        ]

        response = backend.make(client).complete(_req(backend))

        assert response.output == {"output_text": "ok"}
        assert client.messages.create.call_count == 2
        first, second = client.messages.create.call_args_list
        assert "temperature" in first.kwargs
        assert "temperature" not in second.kwargs

    def test_learned_model_skips_temperature_on_next_call(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.side_effect = [
            self._reject(),
            _response([_text_block("ok")]),
            _response([_text_block("ok2")]),
        ]
        provider = backend.make(client)

        provider.complete(_req(backend))  # rejects, then retries without temperature
        provider.complete(_req(backend))  # same model: omit temperature up front

        assert client.messages.create.call_count == 3
        assert "temperature" not in client.messages.create.call_args_list[2].kwargs

    def test_rejection_is_per_model(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.side_effect = [
            self._reject(),
            _response([_text_block("ok")]),
            _response([_text_block("ok2")]),
        ]
        provider = backend.make(client)

        provider.complete(_req(backend, model_id="provider:claude-opus-4-8"))  # learns
        provider.complete(_req(backend, model_id="provider:claude-haiku-4-5"))  # unaffected

        haiku_call = client.messages.create.call_args_list[2]
        assert "temperature" in haiku_call.kwargs

    def test_non_temperature_bad_request_reraises(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.side_effect = _status_error(
            anthropic.BadRequestError, 400, message="max_tokens exceeds the limit"
        )

        with pytest.raises(anthropic.BadRequestError):
            backend.make(client).complete(_req(backend))

        assert client.messages.create.call_count == 1


def _sdk_status_error(client, status, headers=None):
    """The error the SDK client itself raises for an HTTP status."""
    if client == "vertex":
        sdk = anthropic.AnthropicVertex(
            region="us-east5", project_id="p", access_token="t"
        )
    else:
        sdk = anthropic.Anthropic(api_key="k")
    request = httpx.Request("POST", "https://anthropic.example.com")
    response = httpx.Response(status, request=request, headers=headers)
    return sdk._make_status_error("err", body=None, response=response)


class TestRequestId:
    def test_from_a_response(self, backend, mocker):
        message = _response([_text_block("done")])
        message._request_id = "req_011"

        assert backend.make(mocker.Mock()).response_request_id(message) == "req_011"

    def test_none_when_the_response_has_none(self, backend, mocker):
        message = _response([_text_block("done")])

        assert backend.make(mocker.Mock()).response_request_id(message) is None

    def test_from_a_status_error(self, backend, mocker):
        request = httpx.Request("POST", "https://anthropic.example.com")
        response = httpx.Response(
            500, request=request, headers={"request-id": "req_022"}
        )
        error = anthropic.InternalServerError("err", response=response, body=None)

        assert backend.make(mocker.Mock()).error_request_id(error) == "req_022"

    def test_none_for_an_error_without_one(self, backend, mocker):
        provider = backend.make(mocker.Mock())

        assert provider.error_request_id(_status_error(anthropic.InternalServerError, 500)) is None
        assert provider.error_request_id(ValueError("bad")) is None


def _llm_call_records(caplog):
    return [r for r in caplog.records if r.getMessage() == "llm_call"]


class TestRequestIdInCallLog:
    """The request id on the ``llm_call`` line, which matches a call to the
    provider's own records."""

    def test_success_logs_the_response_request_id(self, backend, mocker, caplog):
        client = mocker.Mock()
        message = _response([_text_block("done")])
        message._request_id = "req_011"
        client.messages.create.return_value = message

        with caplog.at_level(logging.INFO):
            backend.make(client).complete(_req(backend))

        (record,) = _llm_call_records(caplog)
        assert record.outcome == "success"
        assert record.request_id == "req_011"
        assert not hasattr(record, "sdk_retry_attempts")

    def test_error_logs_the_status_error_request_id(self, backend, mocker, caplog):
        request = httpx.Request("POST", "https://anthropic.example.com")
        response = httpx.Response(
            500, request=request, headers={"request-id": "req_022"}
        )
        client = mocker.Mock()
        client.messages.create.side_effect = anthropic.InternalServerError(
            "err", response=response, body=None
        )

        with caplog.at_level(logging.INFO), pytest.raises(
            anthropic.InternalServerError
        ):
            backend.make(client).complete(_req(backend))

        (record,) = _llm_call_records(caplog)
        assert record.outcome == "error"
        assert record.request_id == "req_022"
        assert not hasattr(record, "sdk_retry_attempts")


class TestErrorCode:
    def test_uses_exception_class_name(self, backend, mocker):
        provider = backend.make(mocker.Mock())
        exc = _status_error(anthropic.RateLimitError, 429)
        assert provider.error_code(exc) == "RateLimitError"


class TestClassifyError:
    def test_rate_limit_is_throttled(self, backend, mocker):
        provider = backend.make(mocker.Mock())
        assert (
            provider.classify_error(_status_error(anthropic.RateLimitError, 429))
            == ErrorDisposition.THROTTLED
        )

    def test_overloaded_is_throttled(self, backend, mocker):
        provider = backend.make(mocker.Mock())
        assert (
            provider.classify_error(_status_error(anthropic.OverloadedError, 529))
            == ErrorDisposition.THROTTLED
        )

    def test_internal_server_retries(self, backend, mocker):
        provider = backend.make(mocker.Mock())
        assert (
            provider.classify_error(_status_error(anthropic.InternalServerError, 500))
            == ErrorDisposition.RETRY
        )

    # Errors as the real SDK clients build them from a status code. The Vertex
    # client maps 503 and 504 to classes outside InternalServerError, and 529 to
    # InternalServerError; the base client (used by Foundry) maps 529 to
    # OverloadedError.
    @pytest.mark.parametrize("client", ["vertex", "base"])
    @pytest.mark.parametrize(
        ("status", "disposition"),
        [
            (429, ErrorDisposition.THROTTLED),
            (529, ErrorDisposition.THROTTLED),
            # The SDK would retry these itself; with one attempt, the executor does.
            (408, ErrorDisposition.RETRY),
            (409, ErrorDisposition.RETRY),
            (500, ErrorDisposition.RETRY),
            (503, ErrorDisposition.RETRY),
            (504, ErrorDisposition.RETRY),
        ],
    )
    def test_sdk_status_errors(self, backend, mocker, client, status, disposition):
        provider = backend.make(mocker.Mock())
        assert provider.classify_error(_sdk_status_error(client, status)) == disposition

    # The SDK would retry this itself; with one attempt, the executor does.
    @pytest.mark.parametrize("client", ["vertex", "base"])
    def test_should_retry_header_retries(self, backend, mocker, client):
        provider = backend.make(mocker.Mock())
        error = _sdk_status_error(client, 400, headers={"x-should-retry": "true"})
        assert provider.classify_error(error) == ErrorDisposition.RETRY

    # An auth error stops the batch, even if it asks to be retried.
    @pytest.mark.parametrize("client", ["vertex", "base"])
    @pytest.mark.parametrize("status", [401, 403])
    def test_auth_error_aborts_batch_despite_should_retry(
        self, backend, mocker, client, status
    ):
        provider = backend.make(mocker.Mock())
        error = _sdk_status_error(client, status, headers={"x-should-retry": "true"})
        assert provider.classify_error(error) == ErrorDisposition.ABORT_BATCH

    # The SDK wouldn't retry these either.
    @pytest.mark.parametrize("client", ["vertex", "base"])
    @pytest.mark.parametrize("status", [408, 409])
    def test_should_not_retry_header_fails_row(self, backend, mocker, client, status):
        provider = backend.make(mocker.Mock())
        error = _sdk_status_error(client, status, headers={"x-should-retry": "false"})
        assert provider.classify_error(error) == ErrorDisposition.FAIL_ROW

    # The worker retried server errors before it made one attempt, whatever
    # the header said.
    @pytest.mark.parametrize("client", ["vertex", "base"])
    def test_server_error_retries_despite_should_not_retry(
        self, backend, mocker, client
    ):
        provider = backend.make(mocker.Mock())
        error = _sdk_status_error(client, 500, headers={"x-should-retry": "false"})
        assert provider.classify_error(error) == ErrorDisposition.RETRY

    def test_timeout_retries(self, backend, mocker):
        provider = backend.make(mocker.Mock())
        request = httpx.Request("POST", "https://anthropic.example.com")
        assert (
            provider.classify_error(anthropic.APITimeoutError(request=request))
            == ErrorDisposition.RETRY
        )

    def test_auth_aborts_batch(self, backend, mocker):
        provider = backend.make(mocker.Mock())
        assert (
            provider.classify_error(_status_error(anthropic.AuthenticationError, 401))
            == ErrorDisposition.ABORT_BATCH
        )

    def test_permission_denied_aborts_batch(self, backend, mocker):
        provider = backend.make(mocker.Mock())
        assert (
            provider.classify_error(_status_error(anthropic.PermissionDeniedError, 403))
            == ErrorDisposition.ABORT_BATCH
        )

    def test_bad_request_fails_row(self, backend, mocker):
        provider = backend.make(mocker.Mock())
        assert (
            provider.classify_error(_status_error(anthropic.BadRequestError, 400))
            == ErrorDisposition.FAIL_ROW
        )

    def test_connection_error_retries(self, backend, mocker):
        provider = backend.make(mocker.Mock())
        request = httpx.Request("POST", "https://anthropic.example.com")
        assert (
            provider.classify_error(anthropic.APIConnectionError(request=request))
            == ErrorDisposition.RETRY
        )

    def test_generic_exception_fails_row(self, backend, mocker):
        provider = backend.make(mocker.Mock())
        assert provider.classify_error(ValueError("boom")) == ErrorDisposition.FAIL_ROW


_SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "number"}},
    "required": ["score"],
    "additionalProperties": False,
}


def _profiled_req(backend, *, thinking="adaptive", effort=None):
    return ContractRequest(
        model_id=backend.model_ref,
        prompt="judge this",
        max_output_tokens=4012,
        temperature=0.0,
        tools=[],
        forced_tool=None,
        output_format=OutputFormat("evaluation_result", "Return the result", _SCHEMA),
        thinking=thinking,
        effort=effort,
    )


def _profiled_response(blocks, stop_reason="end_turn", stop_details=None):
    response = _response(blocks)
    response.stop_reason = stop_reason
    response.stop_details = stop_details
    return response


class TestRequestProfiles:
    def test_sends_json_outputs_thinking_and_effort(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.return_value = _profiled_response([_text_block('{"score": 1}')])

        backend.make(client).complete(_profiled_req(backend, effort="high"))

        kwargs = client.messages.create.call_args.kwargs
        assert kwargs["output_config"] == {
            "format": {"type": "json_schema", "schema": _SCHEMA},
            "effort": "high",
        }
        assert kwargs["thinking"] == {"type": "adaptive"}
        assert kwargs["max_tokens"] == 4012
        assert "tools" not in kwargs
        assert "tool_choice" not in kwargs

    def test_sends_no_effort_when_unset(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.return_value = _profiled_response([_text_block('{"score": 1}')])

        backend.make(client).complete(_profiled_req(backend))

        assert client.messages.create.call_args.kwargs["output_config"] == {
            "format": {"type": "json_schema", "schema": _SCHEMA}
        }

    def test_sends_no_temperature_with_thinking(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.return_value = _profiled_response([_text_block('{"score": 1}')])

        backend.make(client).complete(_profiled_req(backend))

        client.messages.create.assert_called_once()
        assert "temperature" not in client.messages.create.call_args.kwargs

    def test_existing_requests_send_no_new_fields(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.return_value = _response([_text_block("ok")])

        backend.make(client).complete(_req(backend))

        kwargs = client.messages.create.call_args.kwargs
        assert "output_config" not in kwargs
        assert "thinking" not in kwargs
        assert kwargs["temperature"] == 0.0

    def test_stores_the_json_reply_as_the_tool_input(self, backend, mocker):
        client = mocker.Mock()
        thinking = SimpleNamespace(type="thinking", thinking="let me think")
        client.messages.create.return_value = _profiled_response(
            [thinking, _text_block('{"score": 4}')]
        )

        response = backend.make(client).complete(_profiled_req(backend))

        assert response.output == {"output_text": '{"score": 4}', "tool_uses": [{"score": 4}]}

    def test_records_a_refusal_without_a_result(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.return_value = _profiled_response(
            [],
            stop_reason="refusal",
            stop_details=SimpleNamespace(type="refusal", category="frontier_llm"),
        )

        response = backend.make(client).complete(_profiled_req(backend))

        assert response.output == {
            "output_text": "",
            "stop_reason": "refusal",
            "refusal_category": "frontier_llm",
        }

    def test_records_a_token_cap_stop_without_a_result(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.return_value = _profiled_response(
            [_text_block('{"score": ')], stop_reason="max_tokens"
        )

        response = backend.make(client).complete(_profiled_req(backend))

        assert "tool_uses" not in response.output
        assert response.output["stop_reason"] == "max_tokens"
        assert response.output["result_error"] == "reply is not a JSON object"

    def test_a_token_cap_stop_that_still_parses_is_not_a_result(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.return_value = _profiled_response(
            [_text_block('{"score": 1}')], stop_reason="max_tokens"
        )

        response = backend.make(client).complete(_profiled_req(backend))

        assert response.output == {
            "output_text": '{"score": 1}',
            "result_error": "reply did not finish",
            "stop_reason": "max_tokens",
        }

    def test_records_a_reply_that_is_not_a_json_object(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.return_value = _profiled_response([_text_block("[1, 2]")])

        response = backend.make(client).complete(_profiled_req(backend))

        assert "tool_uses" not in response.output
        assert response.output["stop_reason"] == "end_turn"

    def test_json_outputs_alone_send_no_temperature(self, backend, mocker):
        client = mocker.Mock()
        client.messages.create.return_value = _profiled_response(
            [_text_block('{"score": 1}')]
        )

        backend.make(client).complete(_profiled_req(backend, thinking=None))

        client.messages.create.assert_called_once()
        kwargs = client.messages.create.call_args.kwargs
        assert "temperature" not in kwargs
        assert "thinking" not in kwargs

    def test_publishes_all_request_profile_capabilities(self, backend, mocker):
        provider = backend.make(mocker.Mock())
        assert provider.capabilities == ("output_format", "thinking", "effort")
