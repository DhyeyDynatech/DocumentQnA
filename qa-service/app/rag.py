"""Service layer wrapping the Haystack pipelines.

Holds the long-lived document store + pipelines and exposes three operations the
API routes call: ``ingest``, ``query`` and ``list_documents``. Keeping this thin
layer separate from FastAPI makes the RAG logic easy to test and reuse (the
evaluator reuses ``query`` directly).
"""

from __future__ import annotations

import uuid
from typing import List, Tuple

from haystack import Document

from .config import Settings
from .document_store import build_document_store
from .pipelines import build_indexing_pipeline, build_query_pipeline
from .schemas import DocumentInfo, Source


class RAGService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.document_store = build_document_store(settings)
        self.indexing_pipeline = build_indexing_pipeline(settings, self.document_store)
        self.query_pipeline = build_query_pipeline(settings, self.document_store)

    # --- ingest ------------------------------------------------------------ #
    def ingest(self, title: str, content: str) -> Tuple[str, int]:
        """Chunk + embed + store a document. Returns (doc_id, chunks_indexed)."""
        doc_id = str(uuid.uuid4())
        source_doc = Document(content=content, meta={"doc_id": doc_id, "title": title})

        result = self.indexing_pipeline.run({"splitter": {"documents": [source_doc]}})
        chunks_indexed = result.get("writer", {}).get("documents_written", 0)
        return doc_id, chunks_indexed

    # --- query ------------------------------------------------------------- #
    def query(self, question: str) -> Tuple[str, List[Source]]:
        """Answer a question with grounded citations. Returns (answer, sources)."""
        result = self.query_pipeline.run(
            {
                "text_embedder": {"text": question},
                "prompt_builder": {"question": question},
            },
            include_outputs_from={"retriever"},
        )

        replies = result.get("generator", {}).get("replies", [])
        answer = replies[0].strip() if replies else "I could not find the answer in the provided documents."

        retrieved = result.get("retriever", {}).get("documents", [])
        sources = self._to_sources(retrieved)
        return answer, sources

    @staticmethod
    def _to_sources(documents) -> List[Source]:
        """Map retrieved chunks to citation objects, de-duplicating repeats."""
        sources: List[Source] = []
        seen: set[str] = set()
        for doc in documents:
            meta = doc.meta or {}
            key = f"{meta.get('doc_id')}::{doc.content}"
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                Source(
                    doc_id=meta.get("doc_id", ""),
                    title=meta.get("title", ""),
                    chunk=doc.content,
                )
            )
        return sources

    # --- listing ----------------------------------------------------------- #
    def list_documents(self) -> List[DocumentInfo]:
        """Aggregate stored chunks back into a per-document listing."""
        all_chunks = self.document_store.filter_documents()
        by_doc: dict[str, dict] = {}
        for chunk in all_chunks:
            meta = chunk.meta or {}
            doc_id = meta.get("doc_id")
            if not doc_id:
                continue
            entry = by_doc.setdefault(doc_id, {"title": meta.get("title", ""), "chunks": 0})
            entry["chunks"] += 1

        return [
            DocumentInfo(doc_id=doc_id, title=entry["title"], chunks=entry["chunks"])
            for doc_id, entry in by_doc.items()
        ]
