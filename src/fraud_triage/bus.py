"""Message bus abstraction.

The pipeline is written against `Producer` and `Consumer` protocols, so the
same code runs over an in-memory queue in tests and Kafka/Redpanda in
production. That is not abstraction for its own sake: a fraud pipeline whose
tests need a broker gets tested rarely, and a pipeline that is tested rarely is
where the incidents come from.

`InMemoryBus` is a real implementation with real semantics — ordered, at least
once, replayable — not a mock.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from typing import Any, Protocol


class Producer(Protocol):
    def publish(self, topic: str, key: str, value: dict[str, Any]) -> None: ...


class Consumer(Protocol):
    def poll(self, topic: str, max_records: int = 100) -> list[tuple[str, dict[str, Any]]]: ...


class InMemoryBus:
    """Ordered, replayable, at-least-once.

    `redeliver_first` deliberately re-emits a record so the idempotency path is
    exercised by default rather than only in a test that remembers to.
    """

    def __init__(self, redeliver_first: bool = False) -> None:
        self._topics: dict[str, deque[tuple[str, dict[str, Any]]]] = defaultdict(deque)
        self._history: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
        self._redeliver_first = redeliver_first
        self._redelivered: set[str] = set()

    def publish(self, topic: str, key: str, value: dict[str, Any]) -> None:
        # Round-trip through JSON so a value that cannot be serialised fails
        # here, in the producer, rather than at the broker in production.
        record = (key, json.loads(json.dumps(value)))
        self._topics[topic].append(record)
        self._history[topic].append(record)

    def poll(self, topic: str, max_records: int = 100) -> list[tuple[str, dict[str, Any]]]:
        queue = self._topics[topic]
        out: list[tuple[str, dict[str, Any]]] = []
        while queue and len(out) < max_records:
            record = queue.popleft()
            out.append(record)
            if self._redeliver_first and topic not in self._redelivered:
                self._redelivered.add(topic)
                out.append(record)  # at-least-once, made visible
        return out

    def history(self, topic: str) -> list[tuple[str, dict[str, Any]]]:
        return list(self._history[topic])

    def depth(self, topic: str) -> int:
        return len(self._topics[topic])


class KafkaBus:
    """Kafka/Redpanda binding.

    Imported lazily so `confluent-kafka` is an optional dependency: the repo
    installs, tests and lints without a broker or a C library on the machine.

    Two settings carry the correctness of the whole deployment:
      * `enable.auto.commit=False` — offsets are committed *after* the alert is
        produced, so a crash replays rather than silently drops.
      * `acks=all` — an alert acknowledged by one broker that then dies is an
        alert nobody sees.
    """

    def __init__(self, bootstrap: str, group_id: str = "fraud-triage") -> None:
        try:
            from confluent_kafka import Consumer as CKConsumer  # noqa: PLC0415
            from confluent_kafka import Producer as CKProducer  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - exercised only with the extra
            raise RuntimeError(
                "FRAUD_BUS=kafka requires the 'kafka' extra: pip install '.[kafka]'"
            ) from exc

        self._producer = CKProducer({"bootstrap.servers": bootstrap, "acks": "all"})
        self._consumer = CKConsumer(
            {
                "bootstrap.servers": bootstrap,
                "group.id": group_id,
                "auto.offset.reset": "earliest",
                "enable.auto.commit": False,
            }
        )
        self._subscribed: set[str] = set()

    def publish(self, topic: str, key: str, value: dict[str, Any]) -> None:  # pragma: no cover
        self._producer.produce(topic, key=key.encode(), value=json.dumps(value).encode())
        self._producer.poll(0)

    def poll(  # pragma: no cover
        self, topic: str, max_records: int = 100
    ) -> list[tuple[str, dict[str, Any]]]:
        if topic not in self._subscribed:
            self._consumer.subscribe([topic])
            self._subscribed.add(topic)
        out: list[tuple[str, dict[str, Any]]] = []
        for message in self._consumer.consume(num_messages=max_records, timeout=1.0):
            if message.error():
                continue
            out.append((message.key().decode(), json.loads(message.value())))
        return out

    def commit(self) -> None:  # pragma: no cover
        self._consumer.commit(asynchronous=False)
