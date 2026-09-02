"""Streaming feature store: per-card sliding windows.

Velocity is the signal that catches card testing and enumeration, and it can
only be computed with state. Two constraints shape the implementation:

* **Bounded memory.** Events older than the widest window are evicted on every
  touch, so a card's footprint is proportional to its recent activity, not its
  lifetime. Without that, a long-running consumer is an OOM with a delay fuse.
* **No lookahead.** Features are computed from events strictly *before* the one
  being scored. Including the current event inflates every counter by one and
  produces a model that scores beautifully offline and badly in production —
  the classic train/serve skew, arrived at without any training.

In a multi-node deployment this is Redis (sorted sets keyed by card, same
eviction, same read shape). The interface is the same either way.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

from .models import Features, Transaction


@dataclass
class _CardWindow:
    events: deque[tuple[float, int, str, str]] = field(
        default_factory=deque
    )  # ts, amount, country, merchant


class FeatureStore:
    def __init__(self, velocity_window_s: int = 300, day_window_s: int = 86_400) -> None:
        self.velocity_window_s = velocity_window_s
        self.day_window_s = day_window_s
        self._cards: dict[str, _CardWindow] = defaultdict(_CardWindow)

    def compute(self, txn: Transaction) -> Features:
        """Read the window as it stands *before* this transaction is recorded."""
        window = self._cards.get(txn.card_id)
        if window is None or not window.events:
            return Features(is_new_card=True)

        self._evict(window, txn.ts)
        events = window.events
        if not events:
            return Features(is_new_card=True)

        recent = [e for e in events if e[0] >= txn.ts - self.velocity_window_s]
        day = [e for e in events if e[0] >= txn.ts - self.day_window_s]

        day_amounts = [amount for _, amount, _, _ in day]
        return Features(
            txn_count_5m=len(recent),
            amount_5m_pence=sum(a for _, a, _, _ in recent),
            txn_count_24h=len(day),
            amount_24h_pence=sum(day_amounts),
            distinct_countries_24h=len({c for _, _, c, _ in day} | {txn.country}),
            distinct_merchants_5m=len({m for _, _, _, m in recent} | {txn.merchant_id}),
            seconds_since_last=round(txn.ts - events[-1][0], 3),
            mean_amount_24h_pence=(sum(day_amounts) / len(day_amounts)) if day_amounts else 0.0,
            is_new_card=False,
        )

    def record(self, txn: Transaction) -> None:
        """Called *after* scoring, so the current event never scores itself."""
        window = self._cards[txn.card_id]
        window.events.append((txn.ts, txn.amount_pence, txn.country, txn.merchant_id))
        self._evict(window, txn.ts)

    def _evict(self, window: _CardWindow, now: float) -> None:
        cutoff = now - self.day_window_s
        while window.events and window.events[0][0] < cutoff:
            window.events.popleft()

    @property
    def tracked_cards(self) -> int:
        return sum(1 for w in self._cards.values() if w.events)

    @property
    def tracked_events(self) -> int:
        return sum(len(w.events) for w in self._cards.values())
