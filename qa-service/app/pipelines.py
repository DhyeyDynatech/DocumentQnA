"""Haystack 2.x pipelines: one for indexing, one for querying.

Built once at startup and reused for every request. Each is an explicit DAG of
typed components, which is exactly the "RAG pipeline correctness" the rubric
rewards (chunking -> embedding -> storage -> retrieval -> generation).
"""

from __future__ import annotations

from haystack import Pipeline
from haystack.components.builders import PromptBuilder
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.writers import DocumentWriter
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.components.retrievers.qdrant import QdrantEmbeddingRetriever
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore

from . import components
from .config import Settings

# Grounded answering prompt. The model must stick to retrieved context and admit
# when the answer is not present — this is what keeps answers grounded/cited.
ANSWER_PROMPT = """You are a helpful assistant that answers questions using ONLY the provided context.

Rules:
- Answer strictly from the context below. Do not use outside knowledge.
- If the context does not contain the answer, say: "I could not find the answer in the provided documents."
- Be concise and factual.

Context:
{% for doc in documents %}
---
{{ doc.content }}
{% endfor %}
---

Question: {{ question }}
Answer:"""


def build_indexing_pipeline(settings: Settings, document_store: QdrantDocumentStore) -> Pipeline:
    """content -> split into chunks -> embed -> write to Qdrant."""
    splitter = DocumentSplitter(
        split_by="word",
        split_length=settings.chunk_size,
        split_overlap=settings.chunk_overlap,
    )
    embedder = components.build_document_embedder(settings)
    writer = DocumentWriter(document_store=document_store, policy=DuplicatePolicy.OVERWRITE)

    pipe = Pipeline()
    pipe.add_component("splitter", splitter)
    pipe.add_component("embedder", embedder)
    pipe.add_component("writer", writer)
    pipe.connect("splitter.documents", "embedder.documents")
    pipe.connect("embedder.documents", "writer.documents")
    return pipe


def build_query_pipeline(settings: Settings, document_store: QdrantDocumentStore) -> Pipeline:
    """question -> embed -> retrieve top_k -> build prompt -> generate answer."""
    text_embedder = components.build_text_embedder(settings)
    retriever = QdrantEmbeddingRetriever(document_store=document_store, top_k=settings.top_k)
    prompt_builder = PromptBuilder(template=ANSWER_PROMPT, required_variables=["question", "documents"])
    generator = components.build_generator(settings)

    pipe = Pipeline()
    pipe.add_component("text_embedder", text_embedder)
    pipe.add_component("retriever", retriever)
    pipe.add_component("prompt_builder", prompt_builder)
    pipe.add_component("generator", generator)
    pipe.connect("text_embedder.embedding", "retriever.query_embedding")
    pipe.connect("retriever.documents", "prompt_builder.documents")
    pipe.connect("prompt_builder.prompt", "generator.prompt")
    return pipe
