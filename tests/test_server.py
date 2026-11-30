from pathlib import Path

import pytest
from mcp import Client

from research_assistant.server import create_server

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def test_lists_both_tools_without_paper_dir(tmp_path: Path) -> None:
    async with Client(create_server(tmp_path)) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    assert set(tools) == {"search_papers", "extract_info"}
    search_props = tools["search_papers"].input_schema["properties"]
    assert set(search_props) == {"topic", "max_results"}
    assert search_props["max_results"]["description"] == "Number of papers to return (1-20)."
    assert tools["search_papers"].input_schema["required"] == ["topic"]


async def test_extract_info_reads_from_paper_dir(tmp_path: Path) -> None:
    async with Client(create_server(tmp_path)) as client:
        result = await client.call_tool("extract_info", {"paper_id": "x1"})

    assert not result.is_error
    assert result.content[0].text == "No saved information for paper x1."


async def test_invalid_max_results_is_a_tool_error(tmp_path: Path) -> None:
    async with Client(create_server(tmp_path)) as client:
        result = await client.call_tool("search_papers", {"topic": "physics", "max_results": 50})

    assert result.is_error
    assert "max_results" in result.content[0].text
