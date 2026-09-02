"""The consumer loop.

    poll → validate → dedupe → features → rules → decide → narrate → publish

Failure handling is the interesting part. A malformed message must not stop the
stream: it is validated, dead-lettered with the reason, and the loop continues.
A pipeline that halts on one bad event is a pipeline that halts, because there
is always one bad event.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Any

from pydantic import ValidationError

from .bus import Producer
from .config import Settings, get_settings
from .features import FeatureStore
from .models import Action, Assessment, DeadLetter, PipelineStats, Transaction
from .narrative import (
    Narrator,
    assert_narrative_did_not_change_the_decision,
    build_narrator,
    should_narrate,
)
from .rules import decide, evaluate


class DedupeCache:
    """Bounded LRU of seen event ids.

    Bounded, because the alternative is a set that grows until the pod dies.
    The trade-off is explicit: an event replayed after `capacity` newer events
    is processed twice. At a million ids that is hours of traffic, which is
    longer than any redelivery window worth designing for.
    """

    def __init__(self, capacity: int = 1_000_000) -> None:
        self.capacity = capacity
        self._seen: OrderedDict[str, None] = OrderedDict()

    def seen_before(self, event_id: str) -> bool:
        if event_id in self._seen:
            self._seen.move_to_end(event_id)
            return True
        self._seen[event_id] = None
        if len(self._seen) > self.capacity:
            self._seen.popitem(last=False)
        return False

    def __len__(self) -> int:
        return len(self._seen)


class TriagePipeline:
    def __init__(
        self,
        producer: Producer,
        settings: Settings | None = None,
        narrator: Narrator | None = None,
        store: FeatureStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.producer = producer
        self.narrator = narrator or build_narrator(self.settings)
        self.store = store or FeatureStore(
            self.settings.velocity_window_s, self.settings.day_window_s
        )
        self.dedupe = DedupeCache(self.settings.dedupe_capacity)
        self.stats = PipelineStats()

    def handle_batch(self, records: list[tuple[str, dict[str, Any]]]) -> list[Assessment]:
        return [a for _, payload in records if (a := self.handle(payload)) is not None]

    def handle(self, payload: dict[str, Any]) -> Assessment | None:
        self.stats.consumed += 1
        started = time.perf_counter()

        try:
            txn = Transaction(**payload)
        except (ValidationError, TypeError) as exc:
            self._dead_letter(payload, str(exc))
            return None

        if self.dedupe.seen_before(txn.event_id):
            self.stats.duplicates += 1
            return None

        features = self.store.compute(txn)
        score, hits = evaluate(txn, features)
        action = decide(score, self.settings.review_score, self.settings.block_score)

        # The card's window is updated only after scoring, so a transaction
        # never contributes to its own velocity features.
        self.store.record(txn)

        assessment = Assessment(
            event_id=txn.event_id,
            card_id=txn.card_id,
            score=score,
            action=action,
            hits=hits,
            features=features,
            narrator=self.narrator.name if should_narrate(action) else "none",
        )
        if should_narrate(action):
            assessment.narrative = self.narrator.write(txn, features, action, score, hits)
        assert_narrative_did_not_change_the_decision((score, action), assessment)

        assessment.latency_ms = (time.perf_counter() - started) * 1000
        self.stats.assessed += 1
        self.stats.by_action[action.value] = self.stats.by_action.get(action.value, 0) + 1

        if action is not Action.ALLOW:
            self.producer.publish(
                self.settings.topic_alerts, txn.card_id, assessment.model_dump(mode="json")
            )
            self.stats.alerts += 1
        return assessment

    def _dead_letter(self, payload: Any, error: str) -> None:
        self.stats.dead_lettered += 1
        self.producer.publish(
            self.settings.topic_dlq,
            "invalid",
            DeadLetter(raw=repr(payload)[:2000], error=error, ts=time.time()).model_dump(),
        )
