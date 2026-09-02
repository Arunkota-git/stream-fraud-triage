"""`python -m fraud_triage.cli simulate -n 50000`

Prints throughput and a confusion matrix against the synthetic labels. Numbers
on a synthetic stream are not a claim about production accuracy — they are a
regression harness for the rule set and an honest measure of throughput.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from .bus import InMemoryBus
from .config import get_settings
from .models import Action
from .pipeline import TriagePipeline
from .simulate import ConfusionMatrix, generate


def cmd_simulate(args: argparse.Namespace) -> int:
    settings = get_settings()
    settings.review_score = args.review_score
    settings.block_score = args.block_score

    events = generate(args.n, fraud_rate=args.fraud_rate, seed=args.seed)
    bus = InMemoryBus()
    pipeline = TriagePipeline(bus, settings)

    started = time.perf_counter()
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
    elapsed = time.perf_counter() - started

    report = {
        "events": len(events),
        "elapsed_s": round(elapsed, 3),
        "throughput_per_s": round(len(events) / elapsed) if elapsed else 0,
        "projected_daily_capacity_1_core": round(len(events) / elapsed * 86_400) if elapsed else 0,
        "by_action": pipeline.stats.by_action,
        "alerts": pipeline.stats.alerts,
        "dead_lettered": pipeline.stats.dead_lettered,
        "precision": round(matrix.precision, 4),
        "recall": round(matrix.recall, 4),
        "f1": round(matrix.f1, 4),
        "review_rate": round(matrix.review_rate, 4),
        "confusion": {"tp": matrix.tp, "fp": matrix.fp, "tn": matrix.tn, "fn": matrix.fn},
        "feature_store_cards": pipeline.store.tracked_cards,
        "feature_store_events": pipeline.store.tracked_events,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        width = max(len(k) for k in report)
        for key, value in report.items():
            print(f"  {key:<{width}}  {value}")
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    """Threshold selection is a business trade-off; make it visible."""
    events = generate(args.n, fraud_rate=args.fraud_rate, seed=args.seed)
    settings = get_settings()
    print(f"{'review_at':>10} {'precision':>10} {'recall':>8} {'f1':>7} {'review_rate':>12}")
    for review_at in (20, 30, 40, 50, 60, 70):
        settings.review_score = review_at
        settings.block_score = max(review_at + 20, 70)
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
        print(
            f"{review_at:>10} {matrix.precision:>10.3f} {matrix.recall:>8.3f} "
            f"{matrix.f1:>7.3f} {matrix.review_rate:>12.4f}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fraud-triage")
    sub = parser.add_subparsers(dest="command", required=True)

    for name, handler, help_text in [
        ("simulate", cmd_simulate, "run a labelled synthetic stream"),
        ("sweep", cmd_sweep, "sweep the review threshold and print the trade-off"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("-n", type=int, default=20_000)
        p.add_argument("--fraud-rate", type=float, default=0.02)
        p.add_argument("--seed", type=int, default=7)
        p.add_argument("--json", action="store_true")
        if name == "simulate":
            p.add_argument("--review-score", type=int, default=40)
            p.add_argument("--block-score", type=int, default=70)
        p.set_defaults(func=handler)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
