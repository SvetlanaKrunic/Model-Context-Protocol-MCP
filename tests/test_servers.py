import json
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

import pytest
from mcp import StdioServerParameters

from research_assistant.config import ConfigError
from research_assistant.papers import INFO_FILENAME
from research_assistant.servers import CONFIG_FILENAME, connect_all, load_server_config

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
        ({"mcpServers": {"a": {"url": "http://localhost/mcp"}}}, "only stdio"),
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
