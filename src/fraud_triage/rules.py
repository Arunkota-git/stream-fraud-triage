"""The rule engine. This, and nothing else, decides.

Why deterministic rules own the decision in a fraud pipeline:

* **Regulatory.** A declined transaction needs a reason code you can defend to
  a customer, an ombudsman and an auditor. "The language model felt uneasy" is
  not one.
* **Reproducible.** The same transaction and the same window always produce the
  same score. You can replay yesterday's stream and get yesterday's decisions,
  which is the only way to investigate an incident.
* **Cheap and fast.** Microseconds and no marginal cost, on every transaction.
  An LLM in this path is 300ms and a bill per event, on a stream doing millions
  a day.

The LLM's job is the sentence an analyst reads — see `narrative.py`. It is
handed the decision; it never influences it.

Points are additive and capped: several weak signals should be able to reach
review, but no single rule should be able to block on its own unless it is
genuinely decisive.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .models import Action, Features, RuleHit, Transaction

HIGH_RISK_COUNTRIES = frozenset({"NG", "RU", "KP", "IR"})
HIGH_RISK_MCC = frozenset({"7995", "6051", "5967"})  # gambling, crypto, adult


@dataclass(frozen=True)
class Rule:
    rule_id: str
    description: str
    points: int
    predicate: Callable[[Transaction, Features], bool]


RULES: list[Rule] = [
    Rule(
        "VEL001",
        "6 or more transactions on this card in 5 minutes",
        30,
        lambda t, f: f.txn_count_5m >= 6,
    ),
    Rule(
        "VEL002",
        "4 or more distinct merchants in 5 minutes",
        25,
        lambda t, f: f.distinct_merchants_5m >= 4,
    ),
    Rule(
        "VEL003",
        "under 10 seconds since the previous transaction",
        20,
        lambda t, f: f.seconds_since_last is not None and f.seconds_since_last < 10,
    ),
    Rule(
        "AMT001",
        "amount is more than 5x the card's 24h mean",
        25,
        lambda t, f: f.mean_amount_24h_pence > 0 and t.amount_pence > 5 * f.mean_amount_24h_pence,
    ),
    Rule("AMT002", "single transaction over £2,000", 20, lambda t, f: t.amount_pence > 200_000),
    Rule(
        "AMT003",
        "low-value card-not-present probe under £1",
        20,
        lambda t, f: t.amount_pence < 100 and not t.card_present,
    ),
    Rule(
        "GEO001",
        "3 or more countries on this card in 24h",
        30,
        lambda t, f: f.distinct_countries_24h >= 3,
    ),
    Rule("GEO002", "high-risk country", 20, lambda t, f: t.country in HIGH_RISK_COUNTRIES),
    Rule("MCC001", "high-risk merchant category", 15, lambda t, f: t.mcc in HIGH_RISK_MCC),
    Rule(
        "NEW001",
        "first sighting of this card with a large card-not-present amount",
        20,
        lambda t, f: f.is_new_card and not t.card_present and t.amount_pence > 50_000,
    ),
]

MAX_SCORE = 100


def evaluate(txn: Transaction, features: Features) -> tuple[int, list[RuleHit]]:
    hits = [
        RuleHit(rule_id=r.rule_id, description=r.description, points=r.points)
        for r in RULES
        if r.predicate(txn, features)
    ]
    score = min(MAX_SCORE, sum(h.points for h in hits))
    return score, hits


def decide(score: int, review_at: int, block_at: int) -> Action:
    """Two thresholds, both configurable without a deploy.

    Fraud thresholds are a business trade-off between loss and friction, and
    the right number moves with the season, the portfolio and the fraud
    campaign of the week. Hard-coding it guarantees the wrong number.
    """
    if score >= block_at:
        return Action.BLOCK
    if score >= review_at:
        return Action.REVIEW
    return Action.ALLOW
