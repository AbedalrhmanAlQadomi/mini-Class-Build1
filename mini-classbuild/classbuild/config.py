"""Centralised configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_TIMEOUT_SECONDS = 60
DEFAULT_MAX_RETRIES = 1
MAX_ALLOWED_RETRIES = 3


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    groq_api_key: str
    groq_model: str
    request_timeout_seconds: int
    max_retries: int = DEFAULT_MAX_RETRIES


def _parse_timeout(raw: str | None) -> int:
    if not raw:
        return DEFAULT_TIMEOUT_SECONDS
    try:
        value = int(raw.strip())
    except ValueError:
        return DEFAULT_TIMEOUT_SECONDS
    return value if value > 0 else DEFAULT_TIMEOUT_SECONDS


def _parse_max_retries(raw: str | None) -> int:
    if raw is None or not raw.strip():
        return DEFAULT_MAX_RETRIES
    try:
        value = int(raw.strip())
    except ValueError:
        return DEFAULT_MAX_RETRIES
    return max(0, min(MAX_ALLOWED_RETRIES, value))


def get_settings() -> Settings:
    """Read settings from environment variables with safe defaults."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("GROQ_MODEL", "").strip() or DEFAULT_MODEL
    timeout = _parse_timeout(os.getenv("GROQ_TIMEOUT_SECONDS"))
    max_retries = _parse_max_retries(os.getenv("GROQ_MAX_RETRIES"))
    return Settings(
        groq_api_key=api_key,
        groq_model=model,
        request_timeout_seconds=timeout,
        max_retries=max_retries,
    )
