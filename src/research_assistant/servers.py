"""Read the MCP server list and connect to the servers in it."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx2
from mcp import Client, StdioServerParameters
from mcp.client import Transport
from mcp.client.streamable_http import streamable_http_client

from research_assistant.config import LOCAL_HOSTS, ConfigError

CONFIG_FILENAME = "server_config.json"

ENV_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
# Matches the SDK's defaults: a server may hold a response stream open for minutes.
HTTP_TIMEOUT = httpx2.Timeout(30.0, read=300.0)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RemoteServer:
    """An MCP server reached over Streamable HTTP."""

    url: str
    headers: dict[str, str] = field(default_factory=dict)


ServerParams = StdioServerParameters | RemoteServer


def load_server_config(
    path: Path,
    extra_env: dict[str, str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, ServerParams]:
    """Read servers from a file in the `mcpServers` format used by Claude Desktop.

    Entries with `command` are stdio servers: `extra_env` is added to their environment,
    because the stdio client passes only a small safe subset of this process's environment,
    and a server's own `env` wins. Entries with `url` are remote servers: `${NAME}` in their
    header values is replaced from `environ` (default: the process environment), so tokens
    stay out of the file.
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
    return {
        name: _parse_server(
            name, entry, extra_env or {}, os.environ if environ is None else environ
        )
        for name, entry in servers.items()
    }


def _parse_server(
    name: str, entry: Any, extra_env: dict[str, str], environ: Mapping[str, str]
) -> ServerParams:
    if not isinstance(entry, dict):
        raise ConfigError(f"MCP server {name!r} must be an object")
    if "url" in entry:
        return _parse_remote_server(name, entry, environ)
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


def _parse_remote_server(
    name: str, entry: dict[str, Any], environ: Mapping[str, str]
) -> RemoteServer:
    if "command" in entry:
        raise ConfigError(f"MCP server {name!r} has both 'url' and 'command'; use one")
    url = entry["url"]
    headers = entry.get("headers", {})
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        raise ConfigError(f"MCP server {name!r}: 'url' must be an http:// or https:// URL")
    if not isinstance(headers, dict) or not all(isinstance(v, str) for v in headers.values()):
        raise ConfigError(f"MCP server {name!r}: 'headers' must map names to strings")
    # Headers usually carry a token; over plain HTTP anyone on the network could read it.
    if headers and url.startswith("http://") and urlsplit(url).hostname not in LOCAL_HOSTS:
        raise ConfigError(
            f"MCP server {name!r}: use https:// when sending headers to a remote host"
        )

    def expand(match: re.Match[str]) -> str:
        variable = match.group(1)
        if variable not in environ:
            raise ConfigError(f"MCP server {name!r}: environment variable {variable} is not set")
        return environ[variable]

    return RemoteServer(
        url=url, headers={key: ENV_REFERENCE.sub(expand, value) for key, value in headers.items()}
    )


async def connect_all(stack: AsyncExitStack, servers: dict[str, ServerParams]) -> dict[str, Client]:
    """Connect to each server in order, skipping those that fail to start.

    The connections stay open until `stack` closes.
    """
    clients: dict[str, Client] = {}
    for name, params in servers.items():
        try:
            clients[name] = await stack.enter_async_context(Client(await _transport(stack, params)))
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


async def _transport(
    stack: AsyncExitStack, params: ServerParams
) -> StdioServerParameters | Transport:
    if isinstance(params, StdioServerParameters):
        return params
    http_client = await stack.enter_async_context(
        httpx2.AsyncClient(headers=params.headers, timeout=HTTP_TIMEOUT)
    )
    return streamable_http_client(params.url, http_client=http_client)
