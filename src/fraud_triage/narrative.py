"""The analyst narrative — the only place an LLM appears in this pipeline.

The contract is one-way: the narrator receives a decision that has already been
made and writes the sentence a human reads in the queue. It cannot change the
action, the score, or the reason codes, and the pipeline never parses its
output back into a field. That containment is why an LLM is safe here at all.

`TemplateNarrator` is the default. It is deterministic, free, adds no latency,
and is genuinely adequate — reason codes read well when the rules are written
in English in the first place. `LLMNarrator` is worth its cost only for the
review queue, where a human is about to spend a minute reading; it is pointless
on the 99% of traffic that is allowed silently. `should_narrate()` encodes that.
"""

from __future__ import annotations

from typing import Protocol

import httpx

from .config import Settings
from .models import Action, Assessment, Features, RuleHit, Transaction

SYSTEM_PROMPT = (
    "You write one-paragraph fraud triage notes for human analysts. "
    "You are given a decision that has ALREADY been made by a deterministic rule engine. "
    "Explain the evidence behind it in plain English. Never contradict the decision, never "
    "invent a rule, never suggest a different action. Two sentences maximum."
)


class Narrator(Protocol):
    name: str

    def write(
        self, txn: Transaction, features: Features, action: Action, score: int, hits: list[RuleHit]
    ) -> str: ...


class TemplateNarrator:
    name = "template"

    def write(
        self, txn: Transaction, features: Features, action: Action, score: int, hits: list[RuleHit]
    ) -> str:
        if not hits:
            return (
                f"Allowed at score {score}. No rules fired; "
                f"{features.txn_count_5m} prior transactions on this card in the last 5 minutes."
            )
        reasons = "; ".join(f"{h.rule_id} {h.description}" for h in hits)
        return (
            f"{action.value.capitalize()} at score {score}/100 on card {txn.card_id}: {reasons}. "
            f"Card has {features.txn_count_24h} transactions across "
            f"{features.distinct_countries_24h} country(ies) in 24h."
        )


class LLMNarrator:
    """Falls back to the template on any failure.

    A narrative is a nice-to-have; a stalled fraud pipeline is an outage. This
    class must never be able to cause the second in pursuit of the first.
    """

    name = "llm"

    def __init__(self, settings: Settings, fallback: Narrator | None = None) -> None:
        self._s = settings
        self.fallback = fallback or TemplateNarrator()

    def write(
        self, txn: Transaction, features: Features, action: Action, score: int, hits: list[RuleHit]
    ) -> str:
        facts = {
            "decision": action.value,
            "score": score,
            "reason_codes": [h.rule_id for h in hits],
            "rules_fired": [h.description for h in hits],
            "amount_pence": txn.amount_pence,
            "country": txn.country,
            "card_present": txn.card_present,
            "features": features.model_dump(),
        }
        try:
            resp = httpx.post(
                f"{self._s.openai_base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self._s.openai_api_key}"},
                json={
                    "model": self._s.model,
                    "temperature": 0.2,
                    "max_tokens": 160,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": str(facts)},
                    ],
                },
                timeout=self._s.narrator_timeout_s,
            )
            resp.raise_for_status()
            return str(resp.json()["choices"][0]["message"]["content"]).strip()
        except (httpx.HTTPError, KeyError, ValueError):
            return self.fallback.write(txn, features, action, score, hits)


def build_narrator(settings: Settings) -> Narrator:
    if settings.narrator == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("FRAUD_NARRATOR=openai but FRAUD_OPENAI_API_KEY is unset")
        return LLMNarrator(settings)
    return TemplateNarrator()


def should_narrate(action: Action) -> bool:
    """Only where a human will read it. Prose for the silent 99% is pure cost."""
    return action is not Action.ALLOW


def assert_narrative_did_not_change_the_decision(
    before: tuple[int, Action], assessment: Assessment
) -> None:
    """A runtime guard against the failure mode this design exists to prevent.

    Cheap enough to leave on in production, and it turns a subtle correctness
    bug — someone wiring the narrator's output back into the action — into a
    loud one.
    """
    score, action = before
    if (assessment.score, assessment.action) != (score, action):
        raise RuntimeError(
            "narrative stage mutated the decision: "
            f"{score}/{action} became {assessment.score}/{assessment.action}"
        )
