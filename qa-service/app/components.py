"""Provider factory for Haystack components.

The assignment requires the embedding model and LLM to be swappable via
environment variables. We support two OpenAI-compatible providers:

  * ``openai`` -> public OpenAI API (production)
  * ``azure``  -> Azure AI Foundry / Azure OpenAI (testing)

Haystack ships *distinct* native components per provider, so switching is a
matter of choosing which class to instantiate. Everything downstream (the
pipelines) consumes these factory outputs and is provider-agnostic.
"""

from __future__ import annotations

from haystack.components.embedders import (
    AzureOpenAIDocumentEmbedder,
    AzureOpenAITextEmbedder,
    OpenAIDocumentEmbedder,
    OpenAITextEmbedder,
)
from haystack.components.generators import AzureOpenAIGenerator, OpenAIGenerator
from haystack.utils import Secret

from .config import Settings


class ProviderError(RuntimeError):
    """Raised when provider configuration is incomplete."""


def _require(value: str, name: str) -> str:
    if not value:
        raise ProviderError(
            f"{name} is required for LLM_PROVIDER='azure'. "
            "Set it in your environment / .env file."
        )
    return value


def build_document_embedder(settings: Settings):
    """Embedder for indexing many chunks at once."""
    if settings.llm_provider == "azure":
        return AzureOpenAIDocumentEmbedder(
            azure_endpoint=_require(settings.azure_openai_endpoint, "AZURE_OPENAI_ENDPOINT"),
            azure_deployment=settings.embedding_model,
            api_version=settings.azure_openai_api_version,
            api_key=Secret.from_token(_require(settings.resolved_azure_key, "AZURE_OPENAI_API_KEY")),
        )
    return OpenAIDocumentEmbedder(
        api_key=Secret.from_token(_require(settings.llm_api_key, "LLM_API_KEY")),
        model=settings.embedding_model,
    )


def build_text_embedder(settings: Settings):
    """Embedder for a single query string."""
    if settings.llm_provider == "azure":
        return AzureOpenAITextEmbedder(
            azure_endpoint=_require(settings.azure_openai_endpoint, "AZURE_OPENAI_ENDPOINT"),
            azure_deployment=settings.embedding_model,
            api_version=settings.azure_openai_api_version,
            api_key=Secret.from_token(_require(settings.resolved_azure_key, "AZURE_OPENAI_API_KEY")),
        )
    return OpenAITextEmbedder(
        api_key=Secret.from_token(_require(settings.llm_api_key, "LLM_API_KEY")),
        model=settings.embedding_model,
    )


def build_generator(settings: Settings, *, json_mode: bool = False):
    """Chat/completion generator used both for answering and for the judge.

    When ``json_mode`` is True we ask the model to return strict JSON, which we
    rely on for the LLM-as-judge scoring.
    """
    generation_kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}

    if settings.llm_provider == "azure":
        return AzureOpenAIGenerator(
            azure_endpoint=_require(settings.azure_openai_endpoint, "AZURE_OPENAI_ENDPOINT"),
            azure_deployment=settings.llm_model,
            api_version=settings.azure_openai_api_version,
            api_key=Secret.from_token(_require(settings.resolved_azure_key, "AZURE_OPENAI_API_KEY")),
            generation_kwargs=generation_kwargs,
        )
    return OpenAIGenerator(
        api_key=Secret.from_token(_require(settings.llm_api_key, "LLM_API_KEY")),
        model=settings.llm_model,
        generation_kwargs=generation_kwargs,
    )
