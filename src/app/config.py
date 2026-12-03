"""All settings come from environment variables (or a .env file), read once by pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from secrets import token_urlsafe
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Database: SQLite for local work and tests, Postgres + pgvector in Docker and on AWS.
    database_url: str = f"sqlite+aiosqlite:///{PROJECT_ROOT / 'status.db'}"
    # Create tables and load the synthetic data on startup when the database is empty (local demo).
    # In Docker the entrypoint runs Alembic migrations instead and this is set to false.
    auto_setup: bool = True
    data_dir: Path = PROJECT_ROOT / "data"
    # Where the FAQ comes from: a local file, or s3://bucket/key on AWS.
    faq_source: str = str(PROJECT_ROOT / "data" / "faq.json")

    # Model provider: "fake" runs offline with no key; "openai" covers any OpenAI-compatible API (OpenRouter too).
    llm_provider: Literal["fake", "openai", "anthropic"] = "fake"
    llm_model: str = ""
    llm_base_url: str | None = None
    # Prices in US dollars per million tokens, used only to report cost per conversation.
    price_input_per_mtok: float = 0.0
    price_output_per_mtok: float = 0.0
    max_steps: int = 6

    # Embeddings: "hashing" is offline and deterministic; "openai" calls an embeddings endpoint.
    embedder: Literal["hashing", "openai"] = "hashing"
    embed_model: str = "text-embedding-3-small"
    embed_base_url: str | None = None

    # Security
    session_secret: str = Field(default_factory=lambda: token_urlsafe(32))
    session_ttl_s: int = 900  # a verified session lasts 15 minutes
    staff_api_key: str = Field(default_factory=lambda: token_urlsafe(32))
    max_failed_verifications: int = 5  # per case reference, then the case is locked for a while
    lockout_s: int = 900

    web_dir: Path = PROJECT_ROOT / "web"


@lru_cache
def get_settings() -> Settings:
    return Settings()
