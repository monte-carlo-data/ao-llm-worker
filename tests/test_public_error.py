"""The error text stored on a failed row, which the tenant can read.

A provider error can carry the worker's own infrastructure details: account IDs,
role and inference-profile ARNs, endpoint URLs, cloud project paths. The row gets a
fixed message for the kind of failure, the provider's error code and request id,
and, only when the provider says the request itself was invalid, the provider's
message with those details removed.

The Vertex and Foundry bodies marked as captured are real error responses, with the
project and resource names replaced.
"""

import json
import logging
import threading
from uuid import UUID

import anthropic
import httpx
import pytest
from azure.core.exceptions import ClientAuthenticationError
from botocore.exceptions import (
    ClientError,
    CredentialRetrievalError,
    NoCredentialsError,
    ParamValidationError,
    ReadTimeoutError,
)
from google.auth.exceptions import RefreshError

from llm_worker.clickhouse import LLMInput
from llm_worker.config import BedrockConfig, FoundryConfig, VertexConfig
from llm_worker.errors import redact_infrastructure
from llm_worker.executor import BatchExecutor
from llm_worker.providers.anthropic_messages import AnthropicMessagesProvider
from llm_worker.providers.base import ErrorDisposition, LLMProvider, LLMResponse
from llm_worker.providers.bedrock import BedrockProvider
from llm_worker.providers.foundry import FoundryProvider
from llm_worker.providers.vertex import VertexProvider
from llm_worker.throttle import ThrottleGate

ACCOUNT_ID = "111122223333"
ROLE_ARN = f"arn:aws:iam::{ACCOUNT_ID}:role/worker-task-role"
SESSION_ARN = (
    f"arn:aws:sts::{ACCOUNT_ID}:assumed-role/worker-task-role/"
    "0123456789abcdef0123456789abcdef"
)
PROFILE_ARN = (
    f"arn:aws:bedrock:us-east-1:{ACCOUNT_ID}:application-inference-profile/abc123"
)
GCP_PROJECT = "acme-prod-llm"
AZURE_RESOURCE = "acme-ai"

# Captured from Vertex (Claude on the global endpoint).
VERTEX_TOO_LONG = {
    "type": "error",
    "error": {
        "type": "invalid_request_error",
        "message": "prompt is too long: 2000024 tokens > 200000 maximum",
    },
    "request_id": "req_vrtx_011",
}
VERTEX_MODEL_NOT_FOUND = {
    "error": {
        "code": 404,
        "message": f"Publisher model `projects/{GCP_PROJECT}/locations/global/"
        "publishers/anthropic/models/claude-x` was not found or your project does "
        "not have access to it. Ensure you are using a valid model name and that the "
        "model is available in the specified region. For more information, see: "
        "https://docs.cloud.google.com/gemini-enterprise-agent-platform/resources/"
        "locations.",
        "status": "NOT_FOUND",
    }
}
# Captured from Foundry.
FOUNDRY_OUT_OF_RANGE = {
    "type": "error",
    "error": {"type": "invalid_request_error", "message": "temperature: range: 0..1"},
    "request_id": "req_011",
}
FOUNDRY_DEPLOYMENT_NOT_FOUND = {
    "error": {
        "type": "not_found_error",
        "code": "DeploymentNotFound",
        "message": "The API deployment claude-x does not exist. If you created the "
        "deployment within the last 5 minutes, please wait a moment and try again.",
        "details": "The API deployment claude-x does not exist. If you created the "
        "deployment within the last 5 minutes, please wait a moment and try again.",
    }
}


def _row(row: int = 1) -> LLMInput:
    return LLMInput(UUID(int=1), UUID(int=row), "model-1", "hello", "{}", "")


def _executor(provider: LLMProvider, retry_max_attempts: int = 1) -> BatchExecutor:
    return BatchExecutor(
        provider,
        2,
        retry_max_attempts,
        0,
        throttle_gate=ThrottleGate(0.01, 0.01),
        stop_event=threading.Event(),
        max_row_age_seconds=600,
    )


def _bedrock(mocker, error: Exception) -> BedrockProvider:
    boto = mocker.Mock()
    boto.converse.side_effect = error
    return BedrockProvider(BedrockConfig(region="us-east-1"), boto_client=boto)


def _client_error(
    code: str,
    message: str,
    request_id: str = "",
    *,
    status: int | None = None,
    operation: str = "Converse",
) -> ClientError:
    response: dict = {"Error": {"Code": code, "Message": message}}
    metadata: dict = {}
    if request_id:
        metadata["RequestId"] = request_id
    if status is not None:
        metadata["HTTPStatusCode"] = status
    if metadata:
        response["ResponseMetadata"] = metadata
    return ClientError(response, operation)  # type: ignore[arg-type]


def _anthropic(mocker, error: Exception) -> AnthropicMessagesProvider:
    client = mocker.Mock()
    client.messages.create.side_effect = error
    return AnthropicMessagesProvider(client)


def _status_error(cls, status: int, body, request_id: str = ""):
    request = httpx.Request("POST", "https://anthropic.example.com")
    headers = {"request-id": request_id} if request_id else {}
    response = httpx.Response(status, request=request, headers=headers)
    return cls(f"Error code: {status} - {body}", response=response, body=body)


def _sdk_error(status: int, content: bytes, request_id: str = ""):
    """An error built the way the SDK builds one from a response."""
    request = httpx.Request("POST", "https://anthropic.example.com")
    headers = {"request-id": request_id} if request_id else {}
    response = httpx.Response(status, request=request, headers=headers, content=content)
    return anthropic.Anthropic(api_key="k")._make_status_error_from_response(response)


def _vertex(mocker, error: Exception) -> VertexProvider:
    client = mocker.Mock()
    client.messages.create.side_effect = error
    return VertexProvider(
        VertexConfig(project=GCP_PROJECT, region="global"), client=client
    )


def _foundry(mocker, error: Exception) -> FoundryProvider:
    client = mocker.Mock()
    client.messages.create.side_effect = error
    return FoundryProvider(FoundryConfig(resource=AZURE_RESOURCE), client=client)


def _record(caplog, message: str):
    (record,) = [r for r in caplog.records if r.getMessage() == message]
    return record


class TestRedactInfrastructure:
    @pytest.mark.parametrize(
        "secret",
        [
            ROLE_ARN,
            SESSION_ARN,
            PROFILE_ARN,
            "arn:aws-us-gov:bedrock:us-gov-west-1:111122223333:foundation-model/x",
            # botocore puts the model id, URL-encoded, in the endpoint URL.
            "arn%3Aaws%3Abedrock%3Aus-east-1%3A111122223333%3Aapplication-inference-profile%2Fabc123",
            # A signature error's canonical request encodes it twice.
            "arn%253Aaws%253Abedrock%253Aus-east-1%253A111122223333%253A"
            "application-inference-profile%252Fabc123",
        ],
    )
    def test_removes_arns(self, secret: str) -> None:
        redacted = redact_infrastructure(f"User: {secret} is not authorized")

        assert ACCOUNT_ID not in redacted
        assert "worker-task-role" not in redacted
        assert "abc123" not in redacted
        assert redacted.startswith("User: ")
        assert redacted.endswith(" is not authorized")

    def test_removes_a_bare_account_id(self) -> None:
        assert ACCOUNT_ID not in redact_infrastructure(f"account {ACCOUNT_ID} denied")

    def test_removes_urls_and_cloud_hosts(self) -> None:
        redacted = redact_infrastructure(
            "Could not connect to https://bedrock-runtime.us-east-1.amazonaws.com/model/x "
            "or acme.services.ai.azure.com"
        )

        assert "amazonaws.com" not in redacted
        assert "acme" not in redacted

    def test_removes_cloud_resource_paths(self) -> None:
        redacted = redact_infrastructure(
            f"denied on '//aiplatform.googleapis.com/projects/{GCP_PROJECT}/locations/"
            "us-east5' and /subscriptions/00000000-1111-2222-3333-444444444444/"
            "resourceGroups/acme-rg/providers/Microsoft.CognitiveServices/accounts/acme-ai"
        )

        assert GCP_PROJECT not in redacted
        assert "00000000-1111" not in redacted
        assert "acme-rg" not in redacted
        assert "acme-ai" not in redacted

    def test_removes_configured_names(self) -> None:
        redacted = redact_infrastructure(
            f"Project {GCP_PROJECT.upper()} is not allowed in {AZURE_RESOURCE}",
            names=(GCP_PROJECT, AZURE_RESOURCE, ""),
        )

        assert redacted == "Project <redacted> is not allowed in <redacted>"

    def test_removes_service_account_emails(self) -> None:
        redacted = redact_infrastructure(
            "sa worker@acme-prod-llm.iam.gserviceaccount.com denied"
        )

        assert "acme" not in redacted
        assert "worker@" not in redacted

    @pytest.mark.parametrize(
        "message",
        ["project_number: 123456789", "project 123456789", "Project ID '123456789'"],
    )
    def test_removes_a_project_number(self, message: str) -> None:
        assert "123456789" not in redact_infrastructure(message)

    def test_keeps_an_ordinary_validation_message(self) -> None:
        message = "prompt is too long: 210000 tokens > 200000 maximum"

        assert redact_infrastructure(message) == message

    def test_truncates(self) -> None:
        assert len(redact_infrastructure("x" * 5000)) <= 500

    def test_an_identifier_at_the_cut_is_redacted_not_truncated(self) -> None:
        redacted = redact_infrastructure(
            "x" * 490 + f" {GCP_PROJECT}", names=(GCP_PROJECT,)
        )

        assert len(redacted) == 500
        assert "acme" not in redacted
        assert "111122" not in redact_infrastructure("x" * 490 + f" {ACCOUNT_ID}")

    @pytest.mark.parametrize(
        ("message", "expected"),
        [
            (f"User: {ROLE_ARN} is not authorized", "User: <arn> is not authorized"),
            (f"account {ACCOUNT_ID} denied", "account <account-id> denied"),
            (
                "Could not connect to https://bedrock-runtime.us-east-1.amazonaws.com"
                "/model/x or acme.services.ai.azure.com",
                "Could not connect to <url> or <host>",
            ),
            (
                f"Publisher model `projects/{GCP_PROJECT}/locations/us-east5` was not "
                "found",
                "Publisher model `projects/<redacted>/locations/us-east5` was not found",
            ),
            (
                "sa worker@acme-prod-llm.iam.gserviceaccount.com denied",
                "sa <service-account> denied",
            ),
            (
                "Failed to reach https://gateway.internal.example/v1",
                "Failed to reach <url>",
            ),
            (
                "/subscriptions/0000/resourcegroups/acme-rg/providers/x",
                "/subscriptions/<redacted>/resourcegroups/<redacted>/providers/x",
            ),
            (
                "/Subscriptions/0000/ResourceGroups/acme-rg",
                "/Subscriptions/<redacted>/ResourceGroups/<redacted>",
            ),
            (
                "Credential=ASIAQWERTYUIOPASDFGH/20261228/us-east-1",
                "Credential=<access-key-id>/20261228/us-east-1",
            ),
            ("host acme.openai.azure.us refused", "host <host> refused"),
            ("host acme.openai.azure.cn refused", "host <host> refused"),
            (
                "principal acme-prod-llm.svc.id.goog[ns/ksa] denied",
                "principal <host>[ns/ksa] denied",
            ),
        ],
    )
    def test_exact_output(self, message: str, expected: str) -> None:
        assert redact_infrastructure(message) == expected

    def test_patterns_run_before_configured_names(self) -> None:
        names = (GCP_PROJECT,)

        assert (
            redact_infrastructure(
                f"worker-sa@{GCP_PROJECT}.iam.gserviceaccount.com denied", names
            )
            == "<service-account> denied"
        )
        assert (
            redact_infrastructure(
                f"See https://console.cloud.google.com/projects/{GCP_PROJECT}/"
                "locations/us-east5/endpoints/9 for details",
                names,
            )
            == "See <url> for details"
        )
        assert (
            redact_infrastructure(
                f"Project {GCP_PROJECT} is not allowed to use Publisher Model claude-x",
                names,
            )
            == "Project <redacted> is not allowed to use Publisher Model claude-x"
        )

    @pytest.mark.parametrize(
        ("name", "message"),
        [
            ("claude", "model: claude-opus-4-1 is unavailable"),
            ("ai", "the model is not available"),
            ("acme", "acme-prod-llm_quota exceeded"),
        ],
    )
    def test_a_configured_name_inside_a_longer_name_or_word_is_kept(
        self, name: str, message: str
    ) -> None:
        assert redact_infrastructure(message, names=(name,)) == message

    def test_a_configured_name_after_an_encoded_separator_is_removed(self) -> None:
        redacted = redact_infrastructure(
            f"path projects%2F{GCP_PROJECT}%2Flocations and %253A{GCP_PROJECT}%252F",
            names=(GCP_PROJECT,),
        )

        assert GCP_PROJECT not in redacted

    def test_a_configured_name_before_an_underscore_is_removed(self) -> None:
        assert (
            redact_infrastructure("acme-prod-llm_quota exceeded", names=(GCP_PROJECT,))
            == "<redacted>_quota exceeded"
        )

    def test_a_configured_name_ending_a_longer_word_is_kept(self) -> None:
        assert (
            redact_infrastructure("use the bonsai tokenizer", names=("ai",))
            == "use the bonsai tokenizer"
        )


class TestBedrock:
    def test_access_denied_keeps_no_account_or_role(self, mocker) -> None:
        error = _client_error(
            "AccessDeniedException",
            f"User: {SESSION_ARN} is not authorized to perform: bedrock:InvokeModel "
            f"on resource: {PROFILE_ARN} because no identity-based policy allows "
            f"the bedrock:InvokeModel action (role {ROLE_ARN})",
            request_id="req-ad-1",
            status=403,
        )

        result = _executor(_bedrock(mocker, error)).invoke(_row())

        assert result.status == "failed"
        assert result.error == (
            "Provider denied access (AccessDeniedException), request id req-ad-1"
        )

    def test_validation_keeps_the_message_without_the_profile_arn(self, mocker) -> None:
        error = _client_error(
            "ValidationException",
            f"The provided model identifier {PROFILE_ARN} is invalid.",
            request_id="req-v-1",
        )

        result = _executor(_bedrock(mocker, error)).invoke(_row())

        assert result.error.startswith(
            "Provider rejected the request (ValidationException), request id req-v-1: "
            "The provided model identifier "
        )
        assert result.error.endswith(" is invalid.")
        assert ACCOUNT_ID not in result.error
        assert "abc123" not in result.error

    def test_validation_message_reaches_the_tenant(self, mocker) -> None:
        error = _client_error(
            "ValidationException",
            "prompt is too long: 210000 tokens > 200000 maximum",
        )

        result = _executor(_bedrock(mocker, error)).invoke(_row())

        assert result.error == (
            "Provider rejected the request (ValidationException): "
            "prompt is too long: 210000 tokens > 200000 maximum"
        )

    def test_timeout_after_retries_keeps_no_endpoint(self, mocker) -> None:
        error = ReadTimeoutError(
            endpoint_url=(
                "https://bedrock-runtime.us-east-1.amazonaws.com/model/arn%3Aaws%3A"
                f"bedrock%3Aus-east-1%3A{ACCOUNT_ID}%3Aapplication-inference-profile"
                "%2Fabc123/converse"
            )
        )

        result = _executor(_bedrock(mocker, error), retry_max_attempts=2).invoke(_row())

        assert (
            result.error == "Provider unavailable after 2 attempts (ReadTimeoutError)"
        )

    def test_client_side_validation_reaches_the_tenant(self, mocker) -> None:
        error = ParamValidationError(
            report="Invalid value for parameter inferenceConfig.maxTokens, value: 0, "
            "valid range: 1-inf"
        )

        result = _executor(_bedrock(mocker, error)).invoke(_row())

        assert result.error == (
            "Provider rejected the request (ParamValidationError): Parameter "
            "validation failed:\nInvalid value for parameter "
            "inferenceConfig.maxTokens, value: 0, valid range: 1-inf"
        )

    @pytest.mark.parametrize(
        ("code", "status", "operation"),
        [
            ("InvalidSignatureException", 403, "Converse"),
            ("IncompleteSignatureException", 400, "Converse"),
            ("ExpiredTokenException", 400, "Converse"),
            ("UnrecognizedClientException", 403, "Converse"),
            ("AccessDenied", 403, "AssumeRoleWithWebIdentity"),
            ("IDPCommunicationError", 400, "AssumeRoleWithWebIdentity"),
        ],
    )
    def test_a_credential_error_stores_no_message(
        self, mocker, code: str, status: int, operation: str
    ) -> None:
        # A signature mismatch's message quotes the signed request, session token
        # included.
        error = _client_error(
            code,
            "x-amz-security-token:IQoJb3JpZ2luX2Vj",
            "req-c-1",
            status=status,
            operation=operation,
        )

        result = _executor(_bedrock(mocker, error)).invoke(_row())

        assert (
            result.error
            == f"Provider rejected the request ({code}), request id req-c-1"
        )

    def test_a_missing_resource_stores_the_hint_and_logs_the_message(
        self, mocker, caplog
    ) -> None:
        caplog.set_level(logging.ERROR)
        error = _client_error(
            "ResourceNotFoundException", f"Model {PROFILE_ARN} not found", "req-nf-1"
        )

        result = _executor(_bedrock(mocker, error)).invoke(_row())

        assert result.error == (
            "Provider rejected the request (ResourceNotFoundException), request id "
            f"req-nf-1: {LLMProvider.configuration_hint}"
        )
        assert _record(caplog, "row_failed").provider_message == (
            f"Model {PROFILE_ARN} not found"
        )

    def test_another_rejection_stores_and_logs_no_message(self, mocker, caplog) -> None:
        caplog.set_level(logging.DEBUG)
        error = _client_error(
            "ModelErrorException", "MARKER the model said", "req-me-1", status=424
        )

        result = _executor(_bedrock(mocker, error)).invoke(_row())

        assert result.error == (
            "Provider rejected the request (ModelErrorException), request id req-me-1"
        )
        assert all("MARKER" not in str(r.__dict__) for r in caplog.records)

    def test_retry_keeps_request_id_but_not_message(self, mocker, caplog) -> None:
        caplog.set_level(logging.WARNING)
        error = _client_error(
            "ServiceUnavailableException", "MARKER Bedrock is unavailable", "req-503"
        )
        provider = _bedrock(mocker, error)

        result = _executor(provider, retry_max_attempts=2).invoke(_row())

        assert result.error == (
            "Provider unavailable after 2 attempts (ServiceUnavailableException), "
            "request id req-503"
        )
        assert provider._client.converse.call_count == 2
        assert all("MARKER" not in str(r.__dict__) for r in caplog.records)

    def test_one_attempt_is_singular(self, mocker) -> None:
        error = ReadTimeoutError(endpoint_url="https://example.com")

        result = _executor(_bedrock(mocker, error), retry_max_attempts=1).invoke(_row())

        assert result.error == "Provider unavailable after 1 attempt (ReadTimeoutError)"


class TestAnthropicMessages:
    def test_permission_denied_keeps_no_project(self, mocker) -> None:
        # A Google-shaped body, wrapped in a list.
        body = [
            {
                "error": {
                    "code": 403,
                    "message": "Permission 'aiplatform.endpoints.predict' denied on "
                    f"resource '//aiplatform.googleapis.com/projects/{GCP_PROJECT}/"
                    "locations/us-east5/publishers/anthropic/models/claude'",
                    "status": "PERMISSION_DENIED",
                }
            }
        ]
        error = _status_error(anthropic.PermissionDeniedError, 403, body, "req_403")

        result = _executor(_anthropic(mocker, error)).invoke(_row())

        assert result.error == (
            "Provider denied access (PermissionDeniedError), request id req_403"
        )

    def test_bad_request_keeps_the_provider_message(self, mocker) -> None:
        body = {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "max_tokens: 99999 > 64000, which is the maximum",
            },
        }
        error = _status_error(anthropic.BadRequestError, 400, body, "req_400")

        result = _executor(_anthropic(mocker, error)).invoke(_row())

        assert result.error == (
            "Provider rejected the request (BadRequestError), request id req_400: "
            "max_tokens: 99999 > 64000, which is the maximum"
        )

    def test_vertex_prompt_too_long_reaches_the_tenant(self, mocker) -> None:
        error = _status_error(
            anthropic.BadRequestError, 400, VERTEX_TOO_LONG, "req_vrtx_011"
        )

        result = _executor(_vertex(mocker, error)).invoke(_row())

        assert result.error == (
            "Provider rejected the request (BadRequestError), request id "
            "req_vrtx_011: prompt is too long: 2000024 tokens > 200000 maximum"
        )

    def test_vertex_model_not_found_stores_the_hint(self, mocker, caplog) -> None:
        # Google-shaped errors carry no request id.
        caplog.set_level(logging.ERROR)
        error = _status_error(anthropic.NotFoundError, 404, VERTEX_MODEL_NOT_FOUND)

        result = _executor(_vertex(mocker, error)).invoke(_row())

        assert result.error == (
            f"Provider rejected the request (NotFoundError): {VertexProvider.configuration_hint}"
        )
        assert (
            _record(caplog, "row_failed").provider_message
            == (VERTEX_MODEL_NOT_FOUND["error"]["message"])
        )

    def test_vertex_project_not_allowed_stores_the_hint(self, mocker, caplog) -> None:
        caplog.set_level(logging.ERROR)
        body = {
            "error": {
                "code": 400,
                "message": f"Project {GCP_PROJECT} is not allowed to use Publisher "
                "Model claude-x",
                "status": "FAILED_PRECONDITION",
            }
        }
        error = _status_error(anthropic.BadRequestError, 400, body)

        result = _executor(_vertex(mocker, error)).invoke(_row())

        assert result.error == (
            f"Provider rejected the request (BadRequestError): {VertexProvider.configuration_hint}"
        )
        assert GCP_PROJECT in _record(caplog, "row_failed").provider_message

    def test_google_invalid_argument_reaches_the_tenant(self, mocker) -> None:
        body = {
            "error": {
                "code": 400,
                "message": "max_tokens must be at least 1",
                "status": "INVALID_ARGUMENT",
            }
        }
        error = _status_error(anthropic.BadRequestError, 400, body)

        result = _executor(_vertex(mocker, error)).invoke(_row())

        assert result.error == (
            "Provider rejected the request (BadRequestError): max_tokens must be at "
            "least 1"
        )

    def test_foundry_out_of_range_reaches_the_tenant(self, mocker) -> None:
        error = _status_error(
            anthropic.BadRequestError, 400, FOUNDRY_OUT_OF_RANGE, "req_011"
        )

        result = _executor(_foundry(mocker, error)).invoke(_row())

        assert result.error == (
            "Provider rejected the request (BadRequestError), request id req_011: "
            "temperature: range: 0..1"
        )

    def test_foundry_deployment_not_found_stores_the_hint(self, mocker, caplog) -> None:
        caplog.set_level(logging.ERROR)
        error = _status_error(
            anthropic.NotFoundError, 404, FOUNDRY_DEPLOYMENT_NOT_FOUND, "apim-1"
        )

        result = _executor(_foundry(mocker, error)).invoke(_row())

        assert result.error == (
            "Provider rejected the request (NotFoundError), request id apim-1: "
            f"{LLMProvider.configuration_hint}"
        )
        assert _record(caplog, "row_failed").provider_message.startswith(
            "The API deployment claude-x does not exist."
        )

    def test_an_invalid_request_at_413_reaches_the_tenant(self, mocker) -> None:
        body = {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "Prompt is too long"},
        }
        error = _sdk_error(413, json.dumps(body).encode())

        result = _executor(_anthropic(mocker, error)).invoke(_row())

        assert result.error.endswith(": Prompt is too long")

    @pytest.mark.parametrize(
        ("status", "body"),
        [
            (422, {"error": {"message": "MARKER unprocessable"}}),
            (
                400,
                {
                    "type": "error",
                    "error": {"type": "other_error", "message": "MARKER"},
                },
            ),
        ],
    )
    def test_another_rejection_stores_and_logs_no_message(
        self, mocker, caplog, status: int, body: dict
    ) -> None:
        caplog.set_level(logging.DEBUG)
        error = _sdk_error(status, json.dumps(body).encode())

        result = _executor(_anthropic(mocker, error)).invoke(_row())

        assert result.error == f"Provider rejected the request ({type(error).__name__})"
        assert all("MARKER" not in str(r.__dict__) for r in caplog.records)

    def test_a_top_level_message_is_logged_not_stored(self, mocker, caplog) -> None:
        caplog.set_level(logging.ERROR)
        error = _sdk_error(
            404,
            json.dumps({"statusCode": 404, "message": "Resource not found"}).encode(),
        )

        result = _executor(_anthropic(mocker, error)).invoke(_row())

        assert result.error == (
            f"Provider rejected the request (NotFoundError): {LLMProvider.configuration_hint}"
        )
        assert _record(caplog, "row_failed").provider_message == "Resource not found"

    @pytest.mark.parametrize("status", [400, 404])
    def test_a_non_json_body_is_neither_stored_nor_logged(
        self, mocker, caplog, status: int
    ) -> None:
        caplog.set_level(logging.DEBUG)
        error = _sdk_error(status, b"<html><body>MARKER Not Found</body></html>")

        result = _executor(_anthropic(mocker, error)).invoke(_row())

        assert "MARKER" not in result.error
        assert all("MARKER" not in str(r.__dict__) for r in caplog.records)


class TestConfiguredNames:
    def test_vertex_removes_its_project(self, mocker) -> None:
        body = {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": f"tools.0: schema rejected for project {GCP_PROJECT}",
            },
        }
        error = _status_error(anthropic.BadRequestError, 400, body)

        result = _executor(_vertex(mocker, error)).invoke(_row())

        assert result.error == (
            "Provider rejected the request (BadRequestError): tools.0: schema "
            "rejected for project <redacted>"
        )

    def test_foundry_removes_its_resource(self, mocker) -> None:
        body = {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": f"max_tokens too large for {AZURE_RESOURCE.upper()}",
            },
        }
        error = _status_error(anthropic.BadRequestError, 400, body)

        result = _executor(_foundry(mocker, error)).invoke(_row())

        assert result.error == (
            "Provider rejected the request (BadRequestError): max_tokens too large "
            "for <redacted>"
        )


class TestCredentialErrors:
    """A failure to get the worker's own credentials keeps its message off the row
    and logs it as ``credential_message``; a signature error's message is logged
    nowhere."""

    @pytest.mark.parametrize(
        ("provider", "error"),
        [
            ("vertex", RefreshError("Unable to acquire impersonated credentials")),
            (
                "foundry",
                ClientAuthenticationError(
                    "DefaultAzureCredential failed to retrieve a token"
                ),
            ),
            ("bedrock", NoCredentialsError()),
            (
                "bedrock",
                CredentialRetrievalError(
                    provider="container-role", error_msg="metadata unreachable"
                ),
            ),
        ],
    )
    def test_internal_error_on_the_row_message_in_the_log(
        self, mocker, caplog, provider: str, error: Exception
    ) -> None:
        caplog.set_level(logging.ERROR)
        build = {"vertex": _vertex, "foundry": _foundry, "bedrock": _bedrock}[provider]

        result = _executor(build(mocker, error)).invoke(_row())

        assert result.error == f"Internal error ({type(error).__name__})"
        assert _record(caplog, "row_failed").credential_message == str(error)

    def test_sts_refusal_is_logged_not_stored(self, mocker, caplog) -> None:
        caplog.set_level(logging.ERROR)
        error = _client_error(
            "AccessDenied",
            f"Not authorized to perform sts:AssumeRoleWithWebIdentity on {ROLE_ARN}",
            "req-sts-1",
            status=403,
            operation="AssumeRoleWithWebIdentity",
        )

        result = _executor(_bedrock(mocker, error)).invoke(_row())

        assert result.error == (
            "Provider rejected the request (AccessDenied), request id req-sts-1"
        )
        record = _record(caplog, "row_failed")
        assert record.credential_message == error.response["Error"]["Message"]
        assert not hasattr(record, "provider_message")

    def test_a_signature_error_is_logged_nowhere(self, mocker, caplog) -> None:
        caplog.set_level(logging.DEBUG)
        error = _client_error(
            "InvalidSignatureException",
            "x-amz-security-token:MARKER",
            status=403,
        )

        _executor(_bedrock(mocker, error)).invoke(_row())

        assert all("MARKER" not in str(r.__dict__) for r in caplog.records)


class _Unexpected(LLMProvider):
    def complete(self, request) -> LLMResponse:
        raise KeyError(f"usage {SESSION_ARN}")

    def classify_error(self, exc: BaseException) -> ErrorDisposition:
        return ErrorDisposition.FAIL_ROW


class TestOtherFailures:
    def test_unexpected_exception_names_only_its_type(self) -> None:
        result = _executor(_Unexpected()).invoke(_row())

        assert result.error == "Internal error (KeyError)"

    def test_an_internal_error_logs_its_frames(self, caplog) -> None:
        caplog.set_level(logging.ERROR)

        _executor(_Unexpected()).invoke(_row())

        assert _record(caplog, "row_failed").exc_info is not None

    def test_a_provider_rejection_logs_no_frames(self, mocker, caplog) -> None:
        caplog.set_level(logging.ERROR)
        error = _client_error("ValidationException", "prompt is too long")

        _executor(_bedrock(mocker, error)).invoke(_row())

        assert _record(caplog, "row_failed").exc_info is None

    def test_own_validation_message_is_unchanged(self) -> None:
        row = LLMInput(UUID(int=1), UUID(int=1), "model-1", "hello", "{bad", "")

        result = _executor(_Unexpected()).invoke(row)

        assert result.error.startswith("Invalid JSON in params or tool_config: ")


class TestAuthMessageIsLogged:
    """An access error's message names the denied principal and resource, not
    prompt or output text, so the log keeps it whole for whoever fixes the
    permissions."""

    def test_batch_aborted_logs_the_provider_message(self, mocker, caplog) -> None:
        error = _client_error(
            "AccessDeniedException",
            f"User: {SESSION_ARN} is not authorized",
            status=403,
        )
        caplog.set_level(logging.ERROR)

        list(_executor(_bedrock(mocker, error)).process_batch_iter([_row()]))

        (record,) = [r for r in caplog.records if r.getMessage() == "batch_aborted"]
        assert record.provider_message == f"User: {SESSION_ARN} is not authorized"

    def test_a_rejected_request_logs_no_message(self, mocker, caplog) -> None:
        error = _client_error("ValidationException", "echoes the prompt")
        caplog.set_level(logging.ERROR)

        _executor(_bedrock(mocker, error)).invoke(_row())

        (record,) = [r for r in caplog.records if r.getMessage() == "row_failed"]
        assert not hasattr(record, "provider_message")

    def test_anthropic_access_error_logs_the_provider_message(
        self, mocker, caplog
    ) -> None:
        body = {
            "type": "error",
            "error": {
                "type": "permission_error",
                "message": f"Permission denied on projects/{GCP_PROJECT}",
            },
        }
        error = _status_error(anthropic.PermissionDeniedError, 403, body)
        caplog.set_level(logging.ERROR)

        list(_executor(_anthropic(mocker, error)).process_batch_iter([_row()]))

        (record,) = [r for r in caplog.records if r.getMessage() == "batch_aborted"]
        assert record.provider_message == f"Permission denied on projects/{GCP_PROJECT}"

    def test_anthropic_rejected_request_logs_no_message(self, mocker, caplog) -> None:
        body = {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "echoes the prompt"},
        }
        error = _status_error(anthropic.BadRequestError, 400, body)
        caplog.set_level(logging.DEBUG)

        _executor(_anthropic(mocker, error)).invoke(_row())

        assert all("echoes the prompt" not in str(r.__dict__) for r in caplog.records)


class TestConfigurationHint:
    def test_the_size_clause_is_vertex_only(self, mocker) -> None:
        bedrock = _client_error("ResourceNotFoundException", "Model not found")
        foundry = _sdk_error(404, json.dumps(FOUNDRY_DEPLOYMENT_NOT_FOUND).encode())
        vertex = _sdk_error(404, json.dumps(VERTEX_MODEL_NOT_FOUND).encode())
        first = ": the model, deployment or endpoint isn't available to the worker"

        assert _executor(_bedrock(mocker, bedrock)).invoke(_row()).error.endswith(first)
        assert _executor(_foundry(mocker, foundry)).invoke(_row()).error.endswith(first)
        assert (
            _executor(_vertex(mocker, vertex))
            .invoke(_row())
            .error.endswith(first + ", or the request is too large for the model")
        )

    def test_vertex_size_limit_stores_the_size_clause(self, mocker) -> None:
        # Vertex's answer to a request over its size limit, wrapped in a list.
        body = [
            {
                "error": {
                    "code": 400,
                    "message": "The message size (30037042 bytes) exceeds 30.000MB "
                    "limit.",
                    "status": "FAILED_PRECONDITION",
                }
            }
        ]
        exc = _sdk_error(400, json.dumps(body).encode())

        result = _executor(_vertex(mocker, exc)).invoke(_row())

        assert result.error.endswith("or the request is too large for the model")

    def test_a_list_wrapped_google_body_reaches_the_gate(self, mocker, caplog) -> None:
        caplog.set_level(logging.ERROR)
        invalid = [
            {
                "error": {
                    "code": 400,
                    "message": "max_tokens must be at least 1",
                    "status": "INVALID_ARGUMENT",
                }
            }
        ]
        not_allowed = [
            {
                "error": {
                    "code": 400,
                    "message": f"Project {GCP_PROJECT} is not allowed to use Publisher "
                    "Model claude-x",
                    "status": "FAILED_PRECONDITION",
                }
            }
        ]

        stored = _executor(
            _vertex(mocker, _status_error(anthropic.BadRequestError, 400, invalid))
        ).invoke(_row())
        caplog.clear()
        hinted = _executor(
            _vertex(mocker, _status_error(anthropic.BadRequestError, 400, not_allowed))
        ).invoke(_row())

        assert stored.error.endswith(": max_tokens must be at least 1")
        assert hinted.error.endswith(VertexProvider.configuration_hint)
        assert GCP_PROJECT in _record(caplog, "row_failed").provider_message

    @pytest.mark.parametrize(
        "error",
        [
            {"type": "invalid_request_error", "message": "MARKER prompt text"},
            {
                "code": 404,
                "status": "INVALID_ARGUMENT",
                "message": "MARKER prompt text",
            },
        ],
    )
    def test_an_invalid_request_at_404_is_stored_not_logged(
        self, mocker, caplog, error: dict
    ) -> None:
        caplog.set_level(logging.ERROR)
        exc = _sdk_error(404, json.dumps({"type": "error", "error": error}).encode())

        result = _executor(_vertex(mocker, exc)).invoke(_row())

        assert result.error == (
            "Provider rejected the request (NotFoundError): MARKER prompt text"
        )
        assert all("MARKER" not in str(r.__dict__) for r in caplog.records)


class TestCredentialGuards:
    """The guards that keep a credential error's message, and an access or retry
    row's message, out of every row and log, whatever the gate does."""

    @pytest.mark.parametrize(
        ("code", "status", "operation"),
        [
            ("InvalidSignatureException", 403, "Converse"),
            ("IncompleteSignatureException", 400, "Converse"),
            ("ExpiredTokenException", 400, "Converse"),
            ("UnrecognizedClientException", 403, "Converse"),
            ("ValidationException", 403, "Converse"),
            ("AccessDenied", 403, "AssumeRoleWithWebIdentity"),
            ("ValidationError", 400, "AssumeRoleWithWebIdentity"),
        ],
    )
    def test_a_credential_error_has_no_message(
        self, mocker, code: str, status: int, operation: str
    ) -> None:
        # The one choke point for the row and every log, whatever the disposition.
        error = _client_error(
            code, "x-amz-security-token:MARKER", status=status, operation=operation
        )

        assert _bedrock(mocker, error).error_message(error) == ""

    @pytest.mark.parametrize(
        "disposition", [ErrorDisposition.ABORT_BATCH, ErrorDisposition.RETRY]
    )
    def test_access_and_retry_rows_never_carry_a_message(self, disposition) -> None:
        result = _executor(_AlwaysDescribes(disposition)).invoke(_row())

        assert "MARKER" not in result.error
        assert LLMProvider.configuration_hint not in result.error


class _AlwaysDescribes(LLMProvider):
    def __init__(self, disposition: ErrorDisposition) -> None:
        super().__init__()
        self._disposition = disposition

    def complete(self, request) -> LLMResponse:
        raise RuntimeError("x")

    def classify_error(self, exc: BaseException) -> ErrorDisposition:
        return self._disposition

    def error_message(self, exc: BaseException) -> str | None:
        return "MARKER"

    def message_describes_request(self, exc: BaseException) -> bool:
        return True

    def message_describes_configuration(self, exc: BaseException) -> bool:
        return True
