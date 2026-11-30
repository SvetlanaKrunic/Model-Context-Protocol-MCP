"""Application settings loaded from environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_PAPER_DIR = "papers"


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True, slots=True)
class Settings:
    anthropic_api_key: str | None
    model: str = DEFAULT_MODEL
    log_level: str = DEFAULT_LOG_LEVEL
    paper_dir: Path = Path(DEFAULT_PAPER_DIR)

    def __repr__(self) -> str:
        # Keep the API key out of logs and tracebacks.
        return (
            f"Settings(model={self.model!r}, log_level={self.log_level!r}, "
            f"paper_dir={self.paper_dir!r})"
        )


def load_settings(
    env: Mapping[str, str] | None = None, *, require_api_key: bool = True
) -> Settings:
    """Build settings from the given mapping, or from the process environment and `.env`.

    Passing an explicit mapping skips `.env` loading, which keeps tests isolated
    from the developer's local configuration. The MCP server never calls Claude,
    so it passes `require_api_key=False`.
    """
    if env is None:
        load_dotenv()
        env = os.environ

    api_key = env.get("ANTHROPIC_API_KEY", "").strip() or None
    if api_key is None and require_api_key:
        raise ConfigError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    log_level = env.get("LOG_LEVEL", DEFAULT_LOG_LEVEL).strip().upper()
    if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ConfigError(f"Invalid LOG_LEVEL: {log_level!r}")

    return Settings(
        anthropic_api_key=api_key,
        model=env.get("ANTHROPIC_MODEL", "").strip() or DEFAULT_MODEL,
        log_level=log_level,
        paper_dir=Path(env.get("PAPER_DIR", "").strip() or DEFAULT_PAPER_DIR),
    )
