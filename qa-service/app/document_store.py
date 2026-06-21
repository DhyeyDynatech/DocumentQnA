"""Qdrant document store initialization (via the official Haystack integration).

A single collection holds every chunk. Each chunk is a Haystack ``Document``
whose ``content`` is the chunk text and whose ``meta`` carries ``doc_id``,
``title`` and ``chunk_index`` — that metadata powers both citations (/query)
and the document listing (/documents).
"""

from __future__ import annotations

from haystack_integrations.document_stores.qdrant import QdrantDocumentStore

from .config import Settings


def build_document_store(settings: Settings) -> QdrantDocumentStore:
    return QdrantDocumentStore(
        url=settings.vector_store_url,
        index=settings.vector_index,
        embedding_dim=settings.embedding_dim,
        similarity="cosine",
        # Keep existing data across restarts; created on first use if absent.
        recreate_index=False,
        return_embedding=False,
        wait_result_from_api=True,
    )
