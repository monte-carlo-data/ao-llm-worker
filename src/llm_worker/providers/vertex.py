"""Vertex AI adapter for the LLM worker.

A thin :class:`~llm_worker.providers.anthropic_messages.AnthropicMessagesProvider`
subclass: all request/response translation and error classification are shared
(Vertex and Foundry both speak the Anthropic Messages API); only client
construction differs. Auth is ambient Application Default Credentials via GKE
Workload Identity — no API key.
"""

from anthropic import AnthropicVertex

from llm_worker.config import VertexConfig
from llm_worker.providers.anthropic_messages import AnthropicMessagesProvider
from llm_worker.providers.base import LLMProvider


class VertexProvider(AnthropicMessagesProvider):
    # Vertex rejects a request over its size limit with FAILED_PRECONDITION, the
    # status it also uses for a project that can't use the model.
    configuration_hint = (
        LLMProvider.configuration_hint + ", or the request is too large for the model"
    )

    def __init__(self, config: VertexConfig, client: AnthropicVertex | None = None):
        # AnthropicVertex resolves credentials via google.auth ADC (Workload
        # Identity on GKE); no key is passed. Tests inject a mock client.
        super().__init__(
            client
            or AnthropicVertex(
                project_id=config.project,
                region=config.region,
                timeout=config.timeout,
                # The SDK counts retries, not attempts.
                max_retries=config.max_attempts - 1,
            )
        )
        self.infrastructure_names = (config.project,)

    def credential_error_message(self, exc: BaseException) -> str | None:
        # google-auth raises before the request is built: no ADC, or the
        # metadata server refused or failed to give a token.
        from google.auth.exceptions import GoogleAuthError

        return str(exc) if isinstance(exc, GoogleAuthError) else None
