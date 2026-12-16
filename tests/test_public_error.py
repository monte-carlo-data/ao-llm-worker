"""The error text stored on a failed row, which the tenant can read.

A provider error can carry the worker's own infrastructure details: account IDs,
role and inference-profile ARNs, endpoint URLs, cloud project paths. The row gets a
fixed message for the kind of failure, the provider's error code and request id,
and, only when the provider rejected the request itself, the provider's message
with those details removed.
"""

import logging
import threading
from uuid import UUID

import anthropic
import httpx
import pytest
from botocore.exceptions import ClientError, ParamValidationError, ReadTimeoutError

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


def _client_error(code: str, message: str, request_id: str = "") -> ClientError:
    response: dict = {"Error": {"Code": code, "Message": message}}
    if request_id:
        response["ResponseMetadata"] = {"RequestId": request_id}
    return ClientError(response, "Converse")  # type: ignore[arg-type]


def _anthropic(mocker, error: Exception) -> AnthropicMessagesProvider:
    client = mocker.Mock()
    client.messages.create.side_effect = error
    return AnthropicMessagesProvider(client)


def _status_error(cls, status: int, body, request_id: str = ""):
    request = httpx.Request("POST", "https://anthropic.example.com")
    headers = {"request-id": request_id} if request_id else {}
    response = httpx.Response(status, request=request, headers=headers)
    return cls(f"Error code: {status} - {body}", response=response, body=body)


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


class TestBedrock:
    def test_access_denied_keeps_no_account_or_role(self, mocker) -> None:
        error = _client_error(
            "AccessDeniedException",
            f"User: {SESSION_ARN} is not authorized to perform: bedrock:InvokeModel "
            f"on resource: {PROFILE_ARN} because no identity-based policy allows "
            f"the bedrock:InvokeModel action (role {ROLE_ARN})",
            request_id="req-ad-1",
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


class TestAnthropicMessages:
    def test_permission_denied_keeps_no_project(self, mocker) -> None:
        # Vertex wraps its error body in a list.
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

    def test_not_found_redacts_the_project(self, mocker) -> None:
        body = [
            {
                "error": {
                    "code": 404,
                    "message": f"Publisher model `projects/{GCP_PROJECT}/locations/"
                    "us-east5/publishers/anthropic/models/claude-x` was not found",
                    "status": "NOT_FOUND",
                }
            }
        ]
        error = _status_error(anthropic.NotFoundError, 404, body)

        result = _executor(_anthropic(mocker, error)).invoke(_row())

        assert result.error.startswith(
            "Provider rejected the request (NotFoundError): Publisher model `projects/"
        )
        assert GCP_PROJECT not in result.error


class TestConfiguredNames:
    def test_vertex_removes_its_project(self, mocker) -> None:
        body = [
            {
                "error": {
                    "code": 400,
                    "message": f"Project {GCP_PROJECT} is not allowed to use "
                    "Publisher Model claude-x",
                    "status": "FAILED_PRECONDITION",
                }
            }
        ]
        client = mocker.Mock()
        client.messages.create.side_effect = _status_error(
            anthropic.BadRequestError, 400, body
        )
        provider = VertexProvider(
            VertexConfig(project=GCP_PROJECT, region="us-east5"), client=client
        )

        result = _executor(provider).invoke(_row())

        assert result.error == (
            "Provider rejected the request (BadRequestError): Project <redacted> "
            "is not allowed to use Publisher Model claude-x"
        )

    def test_foundry_removes_its_resource(self, mocker) -> None:
        body = {
            "error": {
                "code": "DeploymentNotFound",
                "message": f"Deployment claude-x not found in resource {AZURE_RESOURCE}",
            }
        }
        client = mocker.Mock()
        client.messages.create.side_effect = _status_error(
            anthropic.NotFoundError, 404, body
        )
        provider = FoundryProvider(
            FoundryConfig(resource=AZURE_RESOURCE), client=client
        )

        result = _executor(provider).invoke(_row())

        assert AZURE_RESOURCE not in result.error
        assert result.error.endswith(
            "Deployment claude-x not found in resource <redacted>"
        )


class _Unexpected(LLMProvider):
    def complete(self, request) -> LLMResponse:
        raise KeyError(f"usage {SESSION_ARN}")

    def classify_error(self, exc: BaseException) -> ErrorDisposition:
        return ErrorDisposition.FAIL_ROW


class TestOtherFailures:
    def test_unexpected_exception_names_only_its_type(self) -> None:
        result = _executor(_Unexpected()).invoke(_row())

        assert result.error == "Internal error (KeyError)"

    def test_own_validation_message_is_unchanged(self) -> None:
        row = LLMInput(UUID(int=1), UUID(int=1), "model-1", "hello", "{bad", "")

        result = _executor(_Unexpected()).invoke(row)

        assert result.error.startswith("Invalid JSON in params or tool_config: ")


class TestAuthMessageIsLogged:
    """An access error's message is about the worker's own credentials, not the
    request, so the log keeps it whole for whoever fixes the permissions."""

    def test_batch_aborted_logs_the_provider_message(self, mocker, caplog) -> None:
        error = _client_error(
            "AccessDeniedException", f"User: {SESSION_ARN} is not authorized"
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
