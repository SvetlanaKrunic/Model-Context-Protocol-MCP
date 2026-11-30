import json
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from mcp import StdioServerParameters

from research_assistant.config import ConfigError
from research_assistant.papers import INFO_FILENAME
from research_assistant.server import create_http_app, create_server
from research_assistant.servers import (
    CONFIG_FILENAME,
    RemoteServer,
    ServerParams,
    connect_all,
    load_server_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def write_config(tmp_path: Path, data: Any) -> Path:
    path = tmp_path / CONFIG_FILENAME
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_loads_servers_and_merges_env(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        {
            "mcpServers": {
                "a": {"command": "uvx", "args": ["pkg"], "env": {"LOG_LEVEL": "DEBUG"}},
                "b": {"command": "npx"},
            }
        },
    )

    servers = load_server_config(path, {"PAPER_DIR": "papers", "LOG_LEVEL": "INFO"})

    assert list(servers) == ["a", "b"]
    assert servers["a"].args == ["pkg"]
    assert servers["a"].env == {"PAPER_DIR": "papers", "LOG_LEVEL": "DEBUG"}
    assert servers["b"].args == []
    assert servers["b"].env == {"PAPER_DIR": "papers", "LOG_LEVEL": "INFO"}


def test_project_config_is_valid() -> None:
    servers = load_server_config(PROJECT_ROOT / CONFIG_FILENAME)

    assert set(servers) == {"research", "fetch", "filesystem"}


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ([], "mcpServers"),
        ({"servers": {}}, "mcpServers"),
        ({"mcpServers": {"a": "uvx"}}, "must be an object"),
        ({"mcpServers": {"a": {"url": "http://x/mcp", "command": "uvx"}}}, "both 'url'"),
        ({"mcpServers": {"a": {"url": "ftp://x/mcp"}}}, "http:// or https://"),
        ({"mcpServers": {"a": {"url": "http://x/mcp", "headers": {"K": 1}}}}, "'headers'"),
        (
            {"mcpServers": {"a": {"url": "http://x.example/mcp", "headers": {"K": "v"}}}},
            "use https://",
        ),
        ({"mcpServers": {"a": {"args": []}}}, "'command'"),
        ({"mcpServers": {"a": {"command": "x", "args": "y"}}}, "'args'"),
        ({"mcpServers": {"a": {"command": "x", "env": {"K": 1}}}}, "'env'"),
    ],
)
def test_rejects_invalid_config(tmp_path: Path, data: Any, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_server_config(write_config(tmp_path, data))


def test_rejects_missing_or_broken_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_server_config(tmp_path / CONFIG_FILENAME)
    (tmp_path / CONFIG_FILENAME).write_text("{oops", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid JSON"):
        load_server_config(tmp_path / CONFIG_FILENAME)


@pytest.mark.anyio
async def test_connect_all_skips_servers_that_fail_to_start(tmp_path: Path) -> None:
    paper_dir = tmp_path / "custom"
    (paper_dir / "topic").mkdir(parents=True)
    (paper_dir / "topic" / INFO_FILENAME).write_text('{"x1": {"title": "Mine"}}', "utf-8")
    research = load_server_config(
        PROJECT_ROOT / CONFIG_FILENAME, {"PAPER_DIR": str(paper_dir), "LOG_LEVEL": "WARNING"}
    )["research"]
    research.cwd = PROJECT_ROOT
    servers = {
        "broken": StdioServerParameters(command="no-such-command-for-tests"),
        "research": research,
    }

    async with AsyncExitStack() as stack:
        clients = await connect_all(stack, servers)
        result = await clients["research"].call_tool("extract_info", {"paper_id": "x1"})

    assert list(clients) == ["research"]
    assert '"title": "Mine"' in result.content[0].text


def test_claude_desktop_example_config_is_valid() -> None:
    servers = load_server_config(PROJECT_ROOT / "claude_desktop_config.example.json")

    assert set(servers) == {"research", "fetch"}
    assert servers["research"].args[:2] == ["--directory", "<PATH_TO_PROJECT>"]


def test_remote_server_headers_expand_environment_variables(tmp_path: Path) -> None:
    entry = {
        "url": "https://example.com/mcp",
        "headers": {"Authorization": "Bearer ${TOKEN}", "X-Static": "plain"},
    }
    path = write_config(tmp_path, {"mcpServers": {"remote": entry}})

    servers = load_server_config(path, environ={"TOKEN": "abc"})

    assert servers["remote"] == RemoteServer(
        url="https://example.com/mcp",
        headers={"Authorization": "Bearer abc", "X-Static": "plain"},
    )
    with pytest.raises(ConfigError, match="TOKEN is not set"):
        load_server_config(path, environ={})


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def http_server_url(tmp_path: Path) -> Iterator[str]:
    port = free_port()
    app = create_http_app(create_server(tmp_path), "127.0.0.1", "remote-token")
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/mcp"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.mark.anyio
async def test_connects_to_remote_server_with_token(http_server_url: str) -> None:
    servers: dict[str, ServerParams] = {
        "remote": RemoteServer(http_server_url, {"Authorization": "Bearer remote-token"}),
        "no-token": RemoteServer(http_server_url),
    }

    async with AsyncExitStack() as stack:
        clients = await connect_all(stack, servers)
        tools = (await clients["remote"].list_tools()).tools

    assert list(clients) == ["remote"]
    assert {tool.name for tool in tools} == {"search_papers", "extract_info"}


def test_local_http_url_may_send_headers(tmp_path: Path) -> None:
    entry = {"url": "http://127.0.0.1:8000/mcp", "headers": {"Authorization": "Bearer t"}}
    path = write_config(tmp_path, {"mcpServers": {"local": entry}})

    assert load_server_config(path)["local"].url == "http://127.0.0.1:8000/mcp"
