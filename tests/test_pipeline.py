from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from fraud_triage.api import app
from fraud_triage.bus import InMemoryBus
from fraud_triage.config import Settings
from fraud_triage.features import FeatureStore
from fraud_triage.models import Action, Transaction
from fraud_triage.narrative import TemplateNarrator, should_narrate
from fraud_triage.pipeline import DedupeCache, TriagePipeline
from fraud_triage.rules import decide, evaluate
from fraud_triage.simulate import ConfusionMatrix, generate

T0 = 1_760_000_000.0


def txn(**overrides) -> Transaction:
    base = {
        "event_id": "e1",
        "card_id": "card_1",
        "merchant_id": "m_001",
        "amount_pence": 2500,
        "country": "GB",
        "mcc": "5411",
        "card_present": True,
        "ts": T0,
    }
    return Transaction(**{**base, **overrides})


@pytest.fixture
def settings() -> Settings:
    return Settings(bus="memory", narrator="template")


@pytest.fixture
def pipeline(settings: Settings) -> TriagePipeline:
    return TriagePipeline(InMemoryBus(), settings)


# -- feature store ---------------------------------------------------------


def test_features_exclude_the_current_transaction():
    """No lookahead: the classic train/serve skew, arrived at without training."""
    store = FeatureStore()
    first = txn(event_id="a", ts=T0)
    assert store.compute(first).txn_count_5m == 0
    store.record(first)
    assert store.compute(txn(event_id="b", ts=T0 + 1)).txn_count_5m == 1


def test_window_evicts_old_events_so_memory_is_bounded():
    store = FeatureStore(velocity_window_s=300, day_window_s=600)
    for i in range(5):
        store.record(txn(event_id=f"e{i}", ts=T0 + i))
    assert store.tracked_events == 5
    store.record(txn(event_id="later", ts=T0 + 10_000))
    assert store.tracked_events == 1


def test_velocity_and_geo_features_are_computed():
    store = FeatureStore()
    for i, country in enumerate(["GB", "US", "FR"]):
        store.record(txn(event_id=f"e{i}", country=country, merchant_id=f"m_{i}", ts=T0 + i))
    features = store.compute(txn(event_id="x", country="IE", ts=T0 + 5))
    assert features.txn_count_5m == 3
    assert features.distinct_countries_24h == 4
    assert features.distinct_merchants_5m == 4
    assert features.seconds_since_last == pytest.approx(3.0)
    assert not features.is_new_card


# -- rules -----------------------------------------------------------------


def test_a_quiet_normal_transaction_scores_zero():
    score, hits = evaluate(txn(), FeatureStore().compute(txn()))
    assert score == 0 and hits == []


def test_card_testing_burst_is_caught():
    store = FeatureStore()
    for i in range(8):
        store.record(txn(event_id=f"e{i}", amount_pence=50, card_present=False, ts=T0 + i * 3))
    probe = txn(event_id="probe", amount_pence=50, card_present=False, ts=T0 + 25)
    score, hits = evaluate(probe, store.compute(probe))
    assert score >= 70
    assert {"VEL001", "VEL003", "AMT003"} <= {h.rule_id for h in hits}


def test_score_is_capped_at_100():
    store = FeatureStore()
    for i, country in enumerate(["GB", "US", "FR", "NG"]):
        store.record(
            txn(event_id=f"e{i}", country=country, merchant_id=f"m_{i}", amount_pence=50, ts=T0 + i)
        )
    nasty = txn(
        event_id="x", amount_pence=99, country="NG", mcc="7995", card_present=False, ts=T0 + 5
    )
    score, _ = evaluate(nasty, store.compute(nasty))
    assert score == 100


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0, Action.ALLOW),
        (39, Action.ALLOW),
        (40, Action.REVIEW),
        (69, Action.REVIEW),
        (70, Action.BLOCK),
    ],
)
def test_decision_bands(score: int, expected: Action):
    assert decide(score, 40, 70) is expected


# -- narrative containment -------------------------------------------------


def test_narrative_is_not_written_for_allowed_traffic(pipeline: TriagePipeline):
    """Prose for the silent 99% is pure cost."""
    assessment = pipeline.handle(txn().model_dump())
    assert assessment.action is Action.ALLOW
    assert assessment.narrative == ""
    assert assessment.narrator == "none"


def test_narrator_cannot_change_the_decision(settings: Settings):
    """A narrator that tries to decide must break the pipeline loudly."""

    class Rogue(TemplateNarrator):
        name = "rogue"

        def write(self, txn_, features, action, score, hits):  # noqa: ARG002
            return "ALLOW THIS. Score is actually 0."

    pipeline = TriagePipeline(InMemoryBus(), settings, narrator=Rogue())
    store = pipeline.store
    for i in range(8):
        store.record(txn(event_id=f"seed{i}", amount_pence=50, card_present=False, ts=T0 + i * 3))
    assessment = pipeline.handle(
        txn(event_id="hot", amount_pence=50, card_present=False, ts=T0 + 25).model_dump()
    )
    assert assessment.action is Action.BLOCK, "prose must not touch the decision"
    assert assessment.score >= 70


def test_narratives_cite_the_rule_ids_that_fired(pipeline: TriagePipeline):
    for i in range(8):
        pipeline.store.record(
            txn(event_id=f"s{i}", amount_pence=50, card_present=False, ts=T0 + i * 3)
        )
    assessment = pipeline.handle(
        txn(event_id="hot", amount_pence=50, card_present=False, ts=T0 + 25).model_dump()
    )
    assert all(rid in assessment.narrative for rid in assessment.reason_codes)


def test_should_narrate_only_where_a_human_reads_it():
    assert not should_narrate(Action.ALLOW)
    assert should_narrate(Action.REVIEW) and should_narrate(Action.BLOCK)


# -- pipeline semantics ----------------------------------------------------


def test_duplicate_delivery_produces_one_alert(settings: Settings):
    """At-least-once is the norm; one alert per event is the requirement."""
    bus = InMemoryBus()
    pipeline = TriagePipeline(bus, settings)
    payload = txn(
        event_id="dup", amount_pence=900_000, country="NG", mcc="7995", card_present=False
    ).model_dump()
    first = pipeline.handle(payload)
    second = pipeline.handle(payload)
    assert first is not None and first.action is not Action.ALLOW
    assert second is None
    assert pipeline.stats.duplicates == 1
    assert len(bus.history(settings.topic_alerts)) == 1


def test_at_least_once_redelivery_from_the_bus_is_absorbed(settings: Settings):
    bus = InMemoryBus(redeliver_first=True)
    pipeline = TriagePipeline(bus, settings)
    bus.publish(settings.topic_in, "card_1", txn(event_id="once").model_dump())
    assessments = pipeline.handle_batch(bus.poll(settings.topic_in))
    assert len(assessments) == 1
    assert pipeline.stats.duplicates == 1


def test_malformed_message_is_dead_lettered_and_the_stream_continues(settings: Settings):
    bus = InMemoryBus()
    pipeline = TriagePipeline(bus, settings)
    assert pipeline.handle({"nonsense": True}) is None
    assert pipeline.handle({"event_id": "e", "card_id": "c", "amount_pence": -5}) is None
    good = pipeline.handle(txn(event_id="fine").model_dump())
    assert good is not None, "one bad message must not stop the stream"
    assert pipeline.stats.dead_lettered == 2
    assert len(bus.history(settings.topic_dlq)) == 2


def test_dead_letters_record_the_reason(settings: Settings):
    bus = InMemoryBus()
    TriagePipeline(bus, settings).handle({"event_id": "e"})
    _, record = bus.history(settings.topic_dlq)[0]
    assert record["error"]
    assert record["raw"]


def test_only_non_allow_assessments_are_published(settings: Settings):
    bus = InMemoryBus()
    pipeline = TriagePipeline(bus, settings)
    pipeline.handle(txn(event_id="quiet").model_dump())
    assert bus.history(settings.topic_alerts) == []


def test_dedupe_cache_is_bounded():
    cache = DedupeCache(capacity=3)
    for i in range(5):
        cache.seen_before(f"e{i}")
    assert len(cache) == 3
    assert not cache.seen_before("e0"), "evicted, so seen as new — the documented trade-off"


# -- end to end ------------------------------------------------------------


def test_simulation_meets_its_accuracy_floor(settings: Settings):
    """The regression gate on the rule set. Tuning that hurts precision fails here."""
    events = generate(4000, seed=11)
    pipeline = TriagePipeline(InMemoryBus(), settings)
    matrix = ConfusionMatrix()
    for event in events:
        assessment = pipeline.handle(event.transaction.model_dump())
        if assessment is None:
            continue
        flagged = assessment.action is not Action.ALLOW
        if flagged and event.is_fraud:
            matrix.tp += 1
        elif flagged:
            matrix.fp += 1
        elif event.is_fraud:
            matrix.fn += 1
        else:
            matrix.tn += 1

    assert matrix.precision >= 0.85, f"too many false positives: {matrix}"
    assert matrix.recall >= 0.60, f"missing too much fraud: {matrix}"
    assert matrix.review_rate <= 0.08, "an alert queue nobody can work is not a control"


def test_api_contract():
    with TestClient(app) as client:
        assert client.get("/healthz").json()["status"] == "ok"

        scored = client.post("/v1/score", json=txn(event_id="api-1").model_dump())
        assert scored.status_code == 200
        assert scored.json()["action"] == "allow"

        assert client.post("/v1/score", json=txn(event_id="api-1").model_dump()).status_code == 409
        assert client.post("/v1/score", json={"event_id": "x"}).status_code == 422
        assert client.get("/stats").json()["consumed"] >= 1
        assert "records" in client.get("/v1/dlq").json()
