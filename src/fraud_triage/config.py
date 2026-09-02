from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FRAUD_", env_file=".env", extra="ignore")

    bus: str = "memory"
    kafka_bootstrap: str = "localhost:19092"
    topic_in: str = "transactions"
    topic_alerts: str = "alerts"
    topic_dlq: str = "transactions.dlq"

    narrator: str = "template"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    narrator_timeout_s: float = 5.0

    review_score: int = 40
    block_score: int = 70

    velocity_window_s: int = 300
    day_window_s: int = 86_400

    #: Bounded so a restart cannot replay an unbounded set into memory.
    dedupe_capacity: int = 1_000_000


def get_settings() -> Settings:
    return Settings()
