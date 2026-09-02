"""A labelled synthetic stream, so the rules can be measured rather than admired.

Three fraud patterns, each chosen because it is what velocity features are for:

* **card testing** — many tiny card-not-present authorisations in seconds,
  probing which stolen numbers still work.
* **bust-out** — a normal-looking card that suddenly spends far above its own
  average.
* **geo-hopping** — the same card transacting in several countries within
  minutes.

The background traffic is deliberately awkward: legitimate cards that transact
often, occasional large but normal purchases, and travellers. A rule set that
only works against easy negatives is a rule set that has never met production.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .models import Transaction

COUNTRIES = ["GB", "GB", "GB", "IE", "FR", "US"]
MERCHANTS = [f"m_{i:03d}" for i in range(60)]


@dataclass
class LabelledEvent:
    transaction: Transaction
    is_fraud: bool


def generate(n: int, fraud_rate: float = 0.02, seed: int = 7) -> list[LabelledEvent]:
    rng = random.Random(seed)
    events: list[LabelledEvent] = []
    now = 1_760_000_000.0
    card_seq = 0

    while len(events) < n:
        if rng.random() < fraud_rate:
            card_seq += 1
            events.extend(_fraud_burst(rng, f"card_f{card_seq:05d}", now + len(events) * 0.7))
        else:
            card_seq += 1
            events.extend(_legit_activity(rng, f"card_g{card_seq:05d}", now + len(events) * 0.7))

    return events[:n]


def _legit_activity(rng: random.Random, card: str, t0: float) -> list[LabelledEvent]:
    out: list[LabelledEvent] = []
    traveller = rng.random() < 0.05
    home = rng.choice(COUNTRIES)
    for i in range(rng.randint(1, 4)):
        country = rng.choice(COUNTRIES) if traveller else home
        out.append(
            LabelledEvent(
                Transaction(
                    event_id=f"{card}-{i}",
                    card_id=card,
                    merchant_id=rng.choice(MERCHANTS),
                    amount_pence=int(abs(rng.gauss(3500, 2500))) + 200,
                    country=country,
                    mcc=rng.choice(["5411", "5812", "5999", "4111"]),
                    card_present=rng.random() < 0.6,
                    # Hours apart: real cards do not fire every few seconds.
                    ts=t0 + i * rng.uniform(3600, 36000),
                ),
                is_fraud=False,
            )
        )
    return out


def _fraud_burst(rng: random.Random, card: str, t0: float) -> list[LabelledEvent]:
    pattern = rng.choice(["card_testing", "bust_out", "geo_hop"])
    out: list[LabelledEvent] = []

    if pattern == "card_testing":
        for i in range(rng.randint(7, 12)):
            out.append(
                LabelledEvent(
                    Transaction(
                        event_id=f"{card}-{i}",
                        card_id=card,
                        merchant_id=rng.choice(MERCHANTS),
                        amount_pence=rng.randint(30, 99),
                        country="GB",
                        mcc="5999",
                        card_present=False,
                        ts=t0 + i * rng.uniform(2, 8),
                    ),
                    is_fraud=True,
                )
            )
        return out

    if pattern == "bust_out":
        # A quiet history first, so the 5x-mean rule has something to work with.
        for i in range(4):
            out.append(
                LabelledEvent(
                    Transaction(
                        event_id=f"{card}-h{i}",
                        card_id=card,
                        merchant_id=rng.choice(MERCHANTS),
                        amount_pence=rng.randint(1500, 4000),
                        country="GB",
                        ts=t0 + i * 900,
                    ),
                    is_fraud=False,
                )
            )
        for i in range(rng.randint(2, 4)):
            out.append(
                LabelledEvent(
                    Transaction(
                        event_id=f"{card}-b{i}",
                        card_id=card,
                        merchant_id=rng.choice(MERCHANTS),
                        amount_pence=rng.randint(250_000, 600_000),
                        country=rng.choice(["GB", "NG", "RU"]),
                        mcc=rng.choice(["6051", "7995"]),
                        card_present=False,
                        ts=t0 + 3600 + i * rng.uniform(20, 90),
                    ),
                    is_fraud=True,
                )
            )
        return out

    for i, country in enumerate(rng.sample(["GB", "US", "FR", "NG", "IE"], 4)):
        out.append(
            LabelledEvent(
                Transaction(
                    event_id=f"{card}-{i}",
                    card_id=card,
                    merchant_id=rng.choice(MERCHANTS),
                    amount_pence=rng.randint(5000, 40000),
                    country=country,
                    card_present=False,
                    ts=t0 + i * rng.uniform(60, 400),
                ),
                is_fraud=True,
            )
        )
    return out


@dataclass
class ConfusionMatrix:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def review_rate(self) -> float:
        total = self.tp + self.fp + self.tn + self.fn
        return (self.tp + self.fp) / total if total else 0.0
