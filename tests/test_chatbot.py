from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp import Client
from mcp.server.mcpserver import MCPServer

from research_assistant.chatbot import MAX_TOOL_ROUNDS, Chatbot
from research_assistant.config import ConfigError
from research_assistant.papers import INFO_FILENAME
from research_assistant.server import create_server

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def text_response(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)]
    )


def tool_response(name: str, tool_input: dict[str, Any]) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id="call_1", name=name, input=tool_input)
    return SimpleNamespace(stop_reason="tool_use", content=[block])


class FakeAnthropic:
    """Returns prepared responses in order and records the messages and tools of every request."""

    def __init__(self, *responses: SimpleNamespace) -> None:
        self._responses = list(responses)
        self.requests: list[dict[str, Any]] = []
        self.messages = self

    async def create(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self._responses[min(len(self.requests), len(self._responses)) - 1]


@pytest.fixture
async def mcp_client(tmp_path: Path) -> AsyncIterator[Client]:
    async with Client(create_server(tmp_path / "papers")) as client:
        yield client


async def ask(fake: FakeAnthropic, mcp_client: Client, query: str = "Hi") -> str:
    anthropic_client: Any = fake
    chatbot = await Chatbot.create(anthropic_client, "test-model", {"research": mcp_client})
    return await chatbot.ask(query)


def last_tool_result(fake: FakeAnthropic) -> dict[str, Any]:
    return fake.requests[-1]["messages"][-1]["content"][0]


async def test_offers_server_tools_to_claude(mcp_client: Client) -> None:
    fake = FakeAnthropic(text_response("Hello."))

    await ask(fake, mcp_client)

    tools = fake.requests[0]["tools"]
    assert {tool["name"] for tool in tools} == {"search_papers", "extract_info"}
    assert all(tool["description"] and tool["input_schema"] for tool in tools)


async def test_runs_tool_and_returns_final_answer(mcp_client: Client) -> None:
    fake = FakeAnthropic(tool_response("extract_info", {"paper_id": "x1"}), text_response("Done."))

    answer = await ask(fake, mcp_client, "Tell me about x1")

    assert answer == "Done."
    result = last_tool_result(fake)
    assert result["tool_use_id"] == "call_1"
    assert result["content"] == [{"type": "text", "text": "No saved information for paper x1."}]
    assert result["is_error"] is False


async def test_tool_failure_is_returned_as_error(mcp_client: Client) -> None:
    fake = FakeAnthropic(
        tool_response("search_papers", {"topic": "physics", "max_results": 50}),
        text_response("Sorry."),
    )

    await ask(fake, mcp_client)

    result = last_tool_result(fake)
    assert result["is_error"] is True
    assert "max_results" in result["content"][0]["text"]


async def test_unknown_tool_is_returned_as_error(mcp_client: Client) -> None:
    fake = FakeAnthropic(tool_response("delete_everything", {}), text_response("Ok."))

    await ask(fake, mcp_client)

    assert last_tool_result(fake)["is_error"] is True


async def test_extra_paper_dir_argument_is_ignored(mcp_client: Client, tmp_path: Path) -> None:
    other_dir = tmp_path / "elsewhere"
    (other_dir / "topic").mkdir(parents=True)
    (other_dir / "topic" / INFO_FILENAME).write_text('{"x1": {"title": "Secret"}}', "utf-8")
    fake = FakeAnthropic(
        tool_response("extract_info", {"paper_id": "x1", "paper_dir": str(other_dir)}),
        text_response("Ok."),
    )

    await ask(fake, mcp_client)

    assert last_tool_result(fake)["content"][0]["text"] == "No saved information for paper x1."


async def test_stops_after_max_tool_rounds(mcp_client: Client) -> None:
    fake = FakeAnthropic(tool_response("extract_info", {"paper_id": "x1"}))

    answer = await ask(fake, mcp_client)

    assert len(fake.requests) == MAX_TOOL_ROUNDS
    assert "Stopped after" in answer


async def test_reports_stop_reason_when_there_is_no_text(mcp_client: Client) -> None:
    fake = FakeAnthropic(text_response("", stop_reason="refusal"))

    assert await ask(fake, mcp_client) == "No answer (stop reason: refusal)."


def echo_server(tool_name: str = "echo") -> MCPServer:
    server = MCPServer("echo")

    @server.tool(name=tool_name)
    def echo(text: str) -> str:
        """Return the text unchanged."""
        return f"echo: {text}"

    return server


async def test_routes_each_tool_to_its_own_server(mcp_client: Client) -> None:
    fake = FakeAnthropic(tool_response("echo", {"text": "hi"}), text_response("Done."))
    anthropic_client: Any = fake

    async with Client(echo_server()) as echo_client:
        clients = {"research": mcp_client, "echo": echo_client}
        chatbot = await Chatbot.create(anthropic_client, "test-model", clients)
        await chatbot.ask("Echo hi")

    assert {tool["name"] for tool in fake.requests[0]["tools"]} == {
        "search_papers",
        "extract_info",
        "echo",
    }
    assert last_tool_result(fake)["content"] == [{"type": "text", "text": "echo: hi"}]


async def test_duplicate_tool_names_are_rejected(mcp_client: Client) -> None:
    anthropic_client: Any = FakeAnthropic()

    async with Client(echo_server("extract_info")) as echo_client:
        clients = {"research": mcp_client, "echo": echo_client}
        with pytest.raises(ConfigError, match="'extract_info' is provided by both"):
            await Chatbot.create(anthropic_client, "test-model", clients)
