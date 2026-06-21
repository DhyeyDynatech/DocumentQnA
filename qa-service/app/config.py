"""Application configuration, loaded from environment variables.

All knobs required by the assignment are configurable here:
  - EMBEDDING_MODEL, LLM_MODEL, LLM_API_KEY
  - VECTOR_STORE_URL
  - chunking (CHUNK_SIZE / CHUNK_OVERLAP) and retrieval (TOP_K)

The service supports two interchangeable providers selected by LLM_PROVIDER:
  - "openai" -> public OpenAI API (production)
  - "azure"  -> Azure AI Foundry / Azure OpenAI (testing)
Both speak the same API; only client construction differs.
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Provider selection -------------------------------------------------
    llm_provider: Literal["openai", "azure"] = "openai"

    # --- Models (work as model names for OpenAI, deployment names for Azure)-
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # --- Credentials --------------------------------------------------------
    # Generic key used by both providers. For Azure, AZURE_OPENAI_API_KEY also
    # works (and takes precedence if both are set on the Azure path).
    llm_api_key: str = ""
    azure_openai_api_key: str = ""
    azure_openai_endpoint: str = ""
    azure_openai_api_version: str = "2024-10-21"

    # --- Vector store -------------------------------------------------------
    vector_store_url: str = "http://localhost:6333"
    vector_index: str = "documents"
    # Dimension of the embedding vectors. 1536 = text-embedding-3-small/ada-002,
    # 3072 = text-embedding-3-large.
    embedding_dim: int = 1536

    # --- Chunking & retrieval ----------------------------------------------
    chunk_size: int = 512      # words per chunk (DocumentSplitter split_by="word")
    chunk_overlap: int = 50    # overlapping words between consecutive chunks
    top_k: int = 4             # chunks retrieved per query

    @property
    def resolved_azure_key(self) -> str:
        """Prefer the Azure-specific key, fall back to the generic one."""
        return self.azure_openai_api_key or self.llm_api_key


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()
