# stream-fraud-triage

**Live demo:** https://stream-fraud-triage.onrender.com (interactive API docs: https://stream-fraud-triage.onrender.com/docs)

**Deterministic rules decide. The LLM only writes the note the analyst reads.**
An event-driven transaction triage pipeline with streaming velocity features, idempotent
consumption, a dead-letter queue, and a labelled simulator that measures the rule set instead of
asserting it works.

![ci](https://github.com/Arunkota-git/stream-fraud-triage/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11+-blue)
![licence](https://img.shields.io/badge/licence-MIT-green)

---

## The design argument

The tempting architecture puts a model in the decision path: feed it the transaction, ask it to
judge. Three things kill that in a regulated payments environment.

- **You owe the customer a reason.** A declined transaction needs a reason code that survives an
  ombudsman complaint. "The model was uneasy" is not one.
- **You owe yourself reproducibility.** Investigating an incident means replaying yesterday's
  stream and getting yesterday's decisions. A sampled model does not give you that.
- **The economics don't work.** 300ms and a per-event bill, on a stream doing millions a day,
  to decide something a rule decides in microseconds.

So the split here is: **rules own the decision, the LLM owns the prose** — and it only writes
prose for the ~3.5% of traffic a human will actually read. `narrative.py` enforces the boundary
at runtime; `test_narrator_cannot_change_the_decision` plants a narrator that tries to overturn
a block and asserts the block stands.

## Pipeline

```mermaid
flowchart LR
    K[(transactions)] --> V[validate]
    V -->|invalid| D[(dlq)]
    V --> ID{seen this event_id?}
    ID -->|yes| X[drop · one alert per event]
    ID --> FS[feature store · per-card sliding windows]
    FS --> R[rule engine · weighted, capped, auditable]
    R --> TH{score band}
    TH -->|allow| S[silent]
    TH -->|review / block| N[narrative · LLM or template]
    N --> A[(alerts)]

    style R fill:#1f6feb,color:#fff
    style N fill:#6e7681,color:#fff
```

Blue decides. Grey describes. They never swap.

## Quickstart

No broker and no API key required — the in-memory bus is a real implementation, not a mock.

```bash
pip install -e ".[dev]"
make test                                   # 23 tests

python -m fraud_triage.cli simulate -n 20000
python -m fraud_triage.cli sweep -n 8000    # the precision/recall trade-off
make run                                    # http://127.0.0.1:8000/docs
```

Against Redpanda:

```bash
docker compose up --build      # redpanda + the triage service
```

## Measured, not asserted

`simulate -n 20000` on a single core, review at 40 / block at 70:

```
  events                           20000
  elapsed_s                        0.497
  throughput_per_s                 40231
  by_action                        {'allow': 19302, 'review': 406, 'block': 292}
  precision                        0.9513
  recall                           0.7394
  f1                               0.8321
  review_rate                      0.0349
  confusion                        {'tp': 664, 'fp': 34, 'tn': 19068, 'fn': 234}
```

Those numbers are on a synthetic stream, so they are a **regression harness for the rule set and
an honest throughput measurement** — not a claim about production accuracy. Anyone quoting a
synthetic F1 as a production number should be asked why.

The threshold sweep is the more useful artefact, because it makes the business trade-off visible
instead of burying it in a constant:

```
 review_at  precision   recall      f1  review_rate
        20      0.316    0.916   0.470       0.1432
        30      0.886    0.825   0.855       0.0460
        40      0.952    0.754   0.842       0.0391
        50      0.953    0.570   0.713       0.0295
        70      1.000    0.337   0.504       0.0166
```

At 20 you catch 92% of fraud and drown the team in a 14% review rate. At 70 every alert is real
and you miss two thirds of it. 30–40 is where a fraud lead would actually live, and *which* of
those depends on the cost of a chargeback versus the cost of an analyst-minute — a business
input, not an engineering one. That is why the threshold is configuration and not a constant.

## Five decisions worth defending

**1. Features are computed strictly from events *before* the one being scored.**
`store.record()` runs after `store.compute()`. Including the current event inflates every
velocity counter by one and produces a system that scores beautifully offline and badly live —
train/serve skew, arrived at without any training. One test pins the ordering.

**2. Windows evict, so memory is bounded.**
A card's footprint is proportional to its recent activity, not its lifetime. Without eviction a
long-running consumer is an OOM with a delay fuse. In a multi-node deployment this is Redis
sorted sets with the same eviction and the same read shape.

**3. Idempotency is a bounded LRU, and the trade-off is stated.**
Every broker worth using is at-least-once, so the pipeline must absorb a redelivery and emit one
alert. The dedupe cache is capped — an unbounded set of seen ids is just a slower leak. The
documented cost: an event replayed after a million newer ones is processed twice. At real
volumes that is hours, which is longer than any redelivery window worth designing for.

**4. A malformed message is dead-lettered, never fatal.**
There is always one bad event. A pipeline that halts on it is a pipeline that halts. Invalid
messages go to the DLQ with the validation error attached, and `/v1/dlq` exposes it — a
dead-letter queue nobody can see is a dead-letter queue nobody drains.

**5. Kafka is an optional dependency.**
`InMemoryBus` has real semantics: ordered, at-least-once (it can deliberately redeliver), and
replayable. So the full test suite runs in half a second with no broker and no C library, which
is the only way a fraud pipeline actually stays tested. `KafkaBus` documents the two settings
that carry the deployment: `enable.auto.commit=False` (commit after the alert is produced, so a
crash replays rather than drops) and `acks=all`.

## Layout

```
src/fraud_triage/
  models.py     Transaction, Features, RuleHit, Assessment
  bus.py        Producer/Consumer protocols; InMemoryBus and KafkaBus
  features.py   per-card sliding windows, bounded, no lookahead
  rules.py      10 weighted rules, capped score, configurable bands  ← read this first
  narrative.py  the only LLM in the system, and the guard that keeps it out of the decision
  pipeline.py   dedupe, DLQ, stats
  simulate.py   three labelled fraud patterns and awkward background traffic
  cli.py        simulate and sweep
  api.py        /healthz, /stats, /v1/score, /v1/alerts, /v1/dlq
```

## Deliberately out of scope

A trained model (the rules are the baseline any model must beat, and most never do), a real
case-management UI, exactly-once semantics via a transactional outbox, and Redis-backed
distributed feature state. Each is an extension point, not an oversight.

## Licence

MIT.
