# Document Q&A Service (RAG)

A document Q&A REST API: upload documents, ask questions, and get **grounded
answers with source citations** using Retrieval-Augmented Generation. Includes
an LLM-as-judge evaluation endpoint.

Built with **FastAPI + Haystack 2.x + Qdrant**, and works with either **OpenAI**
(production) or **Azure AI Foundry / Azure OpenAI** (testing) — selected purely
via environment variables.

---

## Architecture

```
        ┌──────────────────── qa-service (FastAPI) ────────────────────┐
        │                                                              │
ingest ─┼─► DocumentSplitter ─► Embedder ─► DocumentWriter ─┐          │
        │                                                   ▼          │
query ──┼─► TextEmbedder ─► Retriever ─► PromptBuilder ─► Generator    │
        │                       ▲                                      │
        └───────────────────────┼──────────────────────────────────────┘
                                 ▼
                          Qdrant (vector store)
```

- **Indexing pipeline** (`/ingest`): chunk → embed → store in Qdrant.
- **Query pipeline** (`/query`): embed question → retrieve top-k chunks →
  grounded prompt → LLM answer + citations.
- **Evaluation** (`/evaluate`): run each test question through the query
  pipeline, then an LLM judge scores the answer 0–1 against the expected answer.

---

## Quick start (Docker)

```bash
cd qa-service
cp .env.example .env          # then edit .env and set LLM_API_KEY
docker compose up --build
```

This starts two containers — the API on **http://localhost:8000** and **Qdrant**
on `:6333`. Interactive API docs: http://localhost:8000/docs.

> You only need to set `LLM_API_KEY` in `.env` to run with the OpenAI defaults
> (`gpt-4o-mini` + `text-embedding-3-small`). To use Azure instead, see the
> Azure block in `.env.example`.

---

## Endpoints

| Method | Path         | Description                              |
|--------|--------------|------------------------------------------|
| POST   | `/ingest`    | Upload and index a document              |
| POST   | `/query`     | Ask a question, get a grounded answer    |
| GET    | `/documents` | List all indexed documents               |
| POST   | `/evaluate`  | Run LLM-as-judge evaluation on a test set|
| GET    | `/metrics`   | Prometheus metrics                       |
| GET    | `/health`    | Liveness probe                           |

### Example usage

```bash
# Ingest the sample handbook
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d "{\"title\": \"Company Handbook\", \"content\": \"Full-time employees are entitled to 18 days of paid annual leave...\"}"

# Ask a question
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"What is the leave policy?\"}"

# List documents
curl http://localhost:8000/documents

# Evaluate against the sample test set
curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  --data-binary @sample_data/test_set.json

# Metrics
curl http://localhost:8000/metrics
```

A sample document (`sample_data/handbook.md`) and matching evaluation test set
(`sample_data/test_set.json`) are provided.

---

## Configuration

All settings are environment variables (see `.env.example`):

| Variable                   | Default                   | Description                                            |
|----------------------------|---------------------------|--------------------------------------------------------|
| `LLM_PROVIDER`             | `openai`                  | `openai` or `azure`                                    |
| `LLM_MODEL`                | `gpt-4o-mini`             | Chat model (OpenAI) / deployment name (Azure)          |
| `EMBEDDING_MODEL`          | `text-embedding-3-small`  | Embedding model (OpenAI) / deployment name (Azure)     |
| `LLM_API_KEY`              | —                         | API key (used by both providers)                       |
| `VECTOR_STORE_URL`         | `http://qdrant:6333`      | Qdrant connection URL                                  |
| `EMBEDDING_DIM`            | `1536`                    | Must match the embedding model (3072 for `-3-large`)   |
| `CHUNK_SIZE`               | `512`                     | Words per chunk                                        |
| `CHUNK_OVERLAP`            | `50`                      | Overlapping words between chunks                       |
| `TOP_K`                    | `4`                       | Chunks retrieved per query                             |
| `AZURE_OPENAI_ENDPOINT`    | —                         | Azure endpoint (Azure only)                            |
| `AZURE_OPENAI_API_VERSION` | `2024-10-21`              | Azure API version (Azure only)                         |
| `AZURE_OPENAI_API_KEY`     | —                         | Azure key (falls back to `LLM_API_KEY`)                |

### Switching to Azure AI Foundry

Set in `.env`:

```env
LLM_PROVIDER=azure
LLM_MODEL=<your-chat-deployment-name>
EMBEDDING_MODEL=<your-embedding-deployment-name>
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com/
AZURE_OPENAI_API_VERSION=2024-10-21
AZURE_OPENAI_API_KEY=<your-azure-key>
```

No code changes are needed — the provider factory picks the right Haystack
components at startup.

---

## Running locally without Docker

```bash
cd qa-service
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Start Qdrant (e.g. docker run -p 6333:6333 qdrant/qdrant) and point at it:
export VECTOR_STORE_URL=http://localhost:6333
export LLM_API_KEY=sk-...
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## Project layout

```
qa-service/
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── requirements.txt
├── README.md
├── sample_data/
│   ├── handbook.md
│   └── test_set.json
└── app/
    ├── main.py            # FastAPI app + routes
    ├── config.py          # env settings
    ├── schemas.py         # request/response models
    ├── components.py      # OpenAI/Azure provider factory
    ├── document_store.py  # Qdrant store
    ├── pipelines.py       # Haystack indexing + query pipelines
    ├── rag.py             # ingest/query service layer
    ├── evaluate.py        # LLM-as-judge
    └── metrics.py         # Prometheus counters
```
