"""Operational surface.

The service is a stream consumer, not a request/response API — so these
endpoints are for operators: health, throughput counters, a synchronous score
for replay and debugging, and a peek at the dead-letter queue. The last one
matters: a DLQ nobody can see is a DLQ nobody drains.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse

from .bus import InMemoryBus
from .config import get_settings
from .models import Assessment, PipelineStats, Transaction
from .pipeline import TriagePipeline

settings = get_settings()
bus = InMemoryBus()
pipeline = TriagePipeline(bus, settings)

app = FastAPI(
    title="stream-fraud-triage",
    version="0.1.0",
    summary="Deterministic rules decide; the LLM only narrates",
)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    return {
        "status": "ok",
        "bus": settings.bus,
        "narrator": pipeline.narrator.name,
        "thresholds": {"review": settings.review_score, "block": settings.block_score},
        "feature_store": {
            "cards": pipeline.store.tracked_cards,
            "events": pipeline.store.tracked_events,
        },
        "dedupe_entries": len(pipeline.dedupe),
    }


@app.get("/stats", response_model=PipelineStats)
def stats() -> PipelineStats:
    return pipeline.stats


@app.post("/v1/score", response_model=Assessment)
def score(transaction: Transaction) -> Assessment:
    """Score one transaction through the same code path the consumer uses.

    Same pipeline, same feature store, same dedupe — so a replayed event id
    returns 409 rather than quietly producing a second alert.
    """
    assessment = pipeline.handle(transaction.model_dump())
    if assessment is None:
        raise HTTPException(status_code=409, detail="duplicate event_id, already assessed")
    return assessment


@app.get("/v1/dlq")
def dead_letters(limit: int = 20) -> dict[str, Any]:
    records = bus.history(settings.topic_dlq)[-max(1, min(limit, 200)) :]
    return {"count": len(records), "records": [value for _, value in records]}


@app.get("/v1/alerts")
def alerts(limit: int = 20) -> dict[str, Any]:
    records = bus.history(settings.topic_alerts)[-max(1, min(limit, 200)) :]
    return {"count": len(records), "records": [value for _, value in records]}
