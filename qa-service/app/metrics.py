"""Prometheus metrics exposed at /metrics.

The two counters required by the assignment:
  - documents_ingested_total
  - queries_processed_total
"""

from prometheus_client import Counter, make_asgi_app

documents_ingested_total = Counter(
    "documents_ingested_total",
    "Total number of documents indexed.",
)

queries_processed_total = Counter(
    "queries_processed_total",
    "Total number of queries answered.",
)

# ASGI app to mount at /metrics; serves the Prometheus text exposition format.
metrics_app = make_asgi_app()
