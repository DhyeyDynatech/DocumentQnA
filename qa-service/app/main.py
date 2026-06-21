"""FastAPI application: the document Q&A service.

Endpoints (see the assignment spec):
  POST /ingest     - upload & index a document
  POST /query      - ask a grounded question, get an answer + citations
  GET  /documents  - list indexed documents
  POST /evaluate   - LLM-as-judge evaluation over a Q&A test set
  GET  /metrics     - Prometheus metrics
  GET  /health     - liveness probe
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from . import metrics
from .config import get_settings
from .evaluate import Evaluator
from .rag import RAGService
from .schemas import (
    DocumentsResponse,
    EvaluateRequest,
    EvaluateResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("qa-service")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the RAG service and pipelines once, at startup."""
    settings = get_settings()
    logger.info("Starting QA service with provider=%s, model=%s", settings.llm_provider, settings.llm_model)
    app.state.settings = settings
    app.state.rag = RAGService(settings)
    app.state.evaluator = Evaluator(settings, app.state.rag)
    yield


app = FastAPI(
    title="Document Q&A Service",
    description="RAG-based document Q&A API built with FastAPI + Haystack + Qdrant.",
    version="1.0.0",
    lifespan=lifespan,
)

# Prometheus /metrics endpoint.
app.mount("/metrics", metrics.metrics_app)


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse, tags=["rag"])
def ingest(request: IngestRequest):
    rag: RAGService = app.state.rag
    try:
        doc_id, chunks_indexed = rag.ingest(request.title, request.content)
    except Exception as exc:  # noqa: BLE001 - surface upstream/model errors clearly
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=502, detail=f"Ingestion failed: {exc}") from exc

    if chunks_indexed == 0:
        raise HTTPException(status_code=400, detail="Document produced no indexable chunks.")

    metrics.documents_ingested_total.inc()
    return IngestResponse(doc_id=doc_id, chunks_indexed=chunks_indexed, status="success")


@app.post("/query", response_model=QueryResponse, tags=["rag"])
def query(request: QueryRequest):
    rag: RAGService = app.state.rag
    try:
        answer, sources = rag.query(request.question)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Query failed")
        raise HTTPException(status_code=502, detail=f"Query failed: {exc}") from exc

    metrics.queries_processed_total.inc()
    return QueryResponse(answer=answer, sources=sources)


@app.get("/documents", response_model=DocumentsResponse, tags=["rag"])
def list_documents():
    rag: RAGService = app.state.rag
    try:
        documents = rag.list_documents()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Listing documents failed")
        raise HTTPException(status_code=502, detail=f"Listing documents failed: {exc}") from exc
    return DocumentsResponse(documents=documents, total=len(documents))


@app.post("/evaluate", response_model=EvaluateResponse, tags=["evaluation"])
def evaluate(request: EvaluateRequest):
    evaluator: Evaluator = app.state.evaluator
    try:
        return evaluator.evaluate(request.test_cases)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Evaluation failed")
        raise HTTPException(status_code=502, detail=f"Evaluation failed: {exc}") from exc
