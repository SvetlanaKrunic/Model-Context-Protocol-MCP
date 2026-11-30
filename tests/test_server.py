import json
from pathlib import Path

import pytest
from mcp import Client
from mcp.shared.exceptions import MCPError

from research_assistant.papers import INFO_FILENAME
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


def store_paper(paper_dir: Path, topic_slug: str, paper_id: str, title: str) -> None:
    info_path = paper_dir / topic_slug / INFO_FILENAME
    info_path.parent.mkdir(parents=True)
    paper = {
        "title": title,
        "authors": ["Ada Lovelace"],
        "summary": "An abstract.",
        "pdf_url": f"https://arxiv.org/pdf/{paper_id}",
        "published": "2024-05-17",
    }
    info_path.write_text(json.dumps({paper_id: paper}), encoding="utf-8")


async def test_lists_folders_resource_and_topic_template(tmp_path: Path) -> None:
    async with Client(create_server(tmp_path)) as client:
        resources = (await client.list_resources()).resources
        templates = (await client.list_resource_templates()).resource_templates

    assert [str(resource.uri) for resource in resources] == ["papers://folders"]
    assert [template.uri_template for template in templates] == ["papers://{topic}"]


async def test_folders_resource_lists_topics(tmp_path: Path) -> None:
    async with Client(create_server(tmp_path)) as client:
        empty = await client.read_resource("papers://folders")
        store_paper(tmp_path, "quantum_computing", "q1", "Qubits")
        store_paper(tmp_path, "biology", "b1", "Cells")
        filled = await client.read_resource("papers://folders")

    assert "No topics yet." in empty.contents[0].text
    assert "- biology\n- quantum_computing" in filled.contents[0].text


async def test_topic_resource_renders_papers(tmp_path: Path) -> None:
    store_paper(tmp_path, "quantum_computing", "q1", "Qubits")

    async with Client(create_server(tmp_path)) as client:
        result = await client.read_resource("papers://Quantum%20Computing")

    text = result.contents[0].text
    assert text.startswith("# Papers on quantum_computing")
    assert "## Qubits" in text
    assert "**Paper ID:** q1" in text


async def test_unknown_topic_is_an_error(tmp_path: Path) -> None:
    async with Client(create_server(tmp_path)) as client:
        with pytest.raises(MCPError, match="No saved papers for topic"):
            await client.read_resource("papers://nothing_here")


async def test_search_prompt_includes_topic_and_count(tmp_path: Path) -> None:
    async with Client(create_server(tmp_path)) as client:
        result = await client.get_prompt(
            "generate_search_prompt", {"topic": "quantum computing", "num_papers": "3"}
        )

    text = result.messages[0].content.text
    assert "3 papers about 'quantum computing'" in text
    assert "extract_info" in text


async def test_search_prompt_rejects_out_of_range_count(tmp_path: Path) -> None:
    async with Client(create_server(tmp_path)) as client:
        with pytest.raises(MCPError, match="num_papers must be between 1 and 20"):
            await client.get_prompt(
                "generate_search_prompt", {"topic": "physics", "num_papers": "0"}
            )


async def test_topic_resource_tolerates_malformed_entries(tmp_path: Path) -> None:
    info_path = tmp_path / "physics" / INFO_FILENAME
    info_path.parent.mkdir()
    entries = {"bad": "a note", "p1": {"title": "Waves", "authors": "Ada Lovelace"}}
    info_path.write_text(json.dumps(entries), encoding="utf-8")

    async with Client(create_server(tmp_path)) as client:
        text = (await client.read_resource("papers://physics")).contents[0].text

    assert "## Waves" in text
    assert "**Authors:** Ada Lovelace" in text
    assert "bad" not in text


async def test_tools_describe_their_side_effects(tmp_path: Path) -> None:
    async with Client(create_server(tmp_path)) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    search = tools["search_papers"].annotations
    assert (search.read_only_hint, search.destructive_hint, search.open_world_hint) == (
        False,
        False,
        True,
    )
    assert tools["extract_info"].annotations.read_only_hint is True
