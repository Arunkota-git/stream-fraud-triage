from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class Action(StrEnum):
    ALLOW = "allow"
    REVIEW = "review"
    BLOCK = "block"


class Transaction(BaseModel):
    """One event off the stream.

    `event_id` is the idempotency key. At-least-once delivery is the norm on
    every broker worth using, so the pipeline must be able to see the same
    event twice and produce one alert.
    """

    event_id: str = Field(min_length=1, max_length=64)
    card_id: str = Field(min_length=1, max_length=64)
    merchant_id: str = Field(min_length=1, max_length=64)
    amount_pence: int = Field(ge=0, le=100_000_00)
    currency: str = Field(default="GBP", min_length=3, max_length=3)
    country: str = Field(default="GB", min_length=2, max_length=2)
    mcc: str = Field(default="5999", min_length=4, max_length=4)
    card_present: bool = True
    ts: float


class Features(BaseModel):
    """Everything the rules are allowed to see. Computed, never guessed."""

    txn_count_5m: int = 0
    amount_5m_pence: int = 0
    txn_count_24h: int = 0
    amount_24h_pence: int = 0
    distinct_countries_24h: int = 1
    distinct_merchants_5m: int = 1
    seconds_since_last: float | None = None
    mean_amount_24h_pence: float = 0.0
    is_new_card: bool = True


class RuleHit(BaseModel):
    rule_id: str
    description: str
    points: int


class Assessment(BaseModel):
    event_id: str
    card_id: str
    score: int
    action: Action
    hits: list[RuleHit] = Field(default_factory=list)
    features: Features
    narrative: str = ""
    narrator: str = "template"
    latency_ms: float = 0.0

    @property
    def reason_codes(self) -> list[str]:
        return [h.rule_id for h in self.hits]


class DeadLetter(BaseModel):
    raw: str
    error: str
    ts: float


class PipelineStats(BaseModel):
    consumed: int = 0
    duplicates: int = 0
    assessed: int = 0
    alerts: int = 0
    dead_lettered: int = 0
    by_action: dict[str, int] = Field(default_factory=dict)
