"""Read the MCP server list and connect to the servers in it."""

from __future__ import annotations

import json
import logging
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters

from research_assistant.config import ConfigError

CONFIG_FILENAME = "server_config.json"

logger = logging.getLogger(__name__)


def load_server_config(
    path: Path, extra_env: dict[str, str] | None = None
) -> dict[str, StdioServerParameters]:
    """Read stdio servers from a file in the `mcpServers` format used by Claude Desktop.

    `extra_env` is added to every server's environment, because the stdio client passes
    only a small safe subset of this process's environment. A server's own `env` wins.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"MCP server config {path} not found") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(f"MCP server config {path} is not valid JSON: {exc}") from exc

    servers = data.get("mcpServers") if isinstance(data, dict) else None
    if not isinstance(servers, dict):
        raise ConfigError(f"MCP server config {path} must contain an 'mcpServers' object")
    return {name: _parse_server(name, entry, extra_env or {}) for name, entry in servers.items()}


def _parse_server(name: str, entry: Any, extra_env: dict[str, str]) -> StdioServerParameters:
    if not isinstance(entry, dict):
        raise ConfigError(f"MCP server {name!r} must be an object")
    if "url" in entry:
        raise ConfigError(f"MCP server {name!r}: only stdio servers are supported")
    command = entry.get("command")
    args = entry.get("args", [])
    env = entry.get("env", {})
    if not isinstance(command, str) or not command:
        raise ConfigError(f"MCP server {name!r} needs a 'command' string")
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise ConfigError(f"MCP server {name!r}: 'args' must be a list of strings")
    if not isinstance(env, dict) or not all(isinstance(v, str) for v in env.values()):
        raise ConfigError(f"MCP server {name!r}: 'env' must map names to strings")
    return StdioServerParameters(command=command, args=args, env={**extra_env, **env})


async def connect_all(
    stack: AsyncExitStack, servers: dict[str, StdioServerParameters]
) -> dict[str, Client]:
    """Connect to each server in order, skipping those that fail to start.

    The connections stay open until `stack` closes.
    """
    clients: dict[str, Client] = {}
    for name, params in servers.items():
        try:
            clients[name] = await stack.enter_async_context(Client(params))
        except Exception as exc:
            # The client wraps start failures in task groups; show the error inside.
            cause: BaseException = exc
            while isinstance(cause, BaseExceptionGroup) and len(cause.exceptions) == 1:
                cause = cause.exceptions[0]
            logger.warning("Skipping MCP server %r, it failed to start: %r", name, cause)
            logger.debug("Start failure of %r", name, exc_info=True)
        else:
            logger.info("Connected to MCP server %r", name)
    return clients
