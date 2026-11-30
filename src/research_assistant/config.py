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
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
TRANSPORTS = {"stdio", "http"}
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True, slots=True)
class Settings:
    anthropic_api_key: str | None
    model: str = DEFAULT_MODEL
    log_level: str = DEFAULT_LOG_LEVEL
    paper_dir: Path = Path(DEFAULT_PAPER_DIR)
    mcp_transport: str = "stdio"
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    mcp_auth_token: str | None = None

    def __repr__(self) -> str:
        # Keep the API key and the server token out of logs and tracebacks.
        return (
            f"Settings(model={self.model!r}, log_level={self.log_level!r}, "
            f"paper_dir={self.paper_dir!r}, mcp_transport={self.mcp_transport!r}, "
            f"host={self.host!r}, port={self.port!r})"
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

    transport = env.get("MCP_TRANSPORT", "").strip().lower() or "stdio"
    if transport not in TRANSPORTS:
        raise ConfigError(f"Invalid MCP_TRANSPORT: {transport!r} (use 'stdio' or 'http')")

    port_text = env.get("PORT", "").strip() or str(DEFAULT_PORT)
    if not port_text.isdigit() or not 1 <= int(port_text) <= 65535:
        raise ConfigError(f"Invalid PORT: {port_text!r}")

    host = env.get("HOST", "").strip() or DEFAULT_HOST
    token = env.get("MCP_AUTH_TOKEN", "").strip() or None
    if transport == "http" and host not in LOCAL_HOSTS and token is None:
        raise ConfigError(
            f"MCP_AUTH_TOKEN is required when the HTTP server listens on {host!r}, "
            "which is reachable from other machines."
        )

    return Settings(
        anthropic_api_key=api_key,
        model=env.get("ANTHROPIC_MODEL", "").strip() or DEFAULT_MODEL,
        log_level=log_level,
        paper_dir=Path(env.get("PAPER_DIR", "").strip() or DEFAULT_PAPER_DIR),
        mcp_transport=transport,
        host=host,
        port=int(port_text),
        mcp_auth_token=token,
    )
