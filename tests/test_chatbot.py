from pathlib import Path
from types import SimpleNamespace
from typing import Any

from research_assistant.chatbot import MAX_TOOL_ROUNDS, Chatbot


def text_response(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)]
    )


def tool_response(name: str, tool_input: dict[str, Any]) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id="call_1", name=name, input=tool_input)
    return SimpleNamespace(stop_reason="tool_use", content=[block])


class FakeClient:
    """Returns prepared responses in order and records the messages of every request."""

    def __init__(self, *responses: SimpleNamespace) -> None:
        self._responses = list(responses)
        self.requests: list[list[Any]] = []
        self.messages = self

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append(list(kwargs["messages"]))
        return self._responses[min(len(self.requests), len(self._responses)) - 1]


def make_chatbot(client: FakeClient, paper_dir: Path) -> Chatbot:
    fake: Any = client
    return Chatbot(fake, "test-model", paper_dir)


def last_tool_result(client: FakeClient) -> dict[str, Any]:
    return client.requests[-1][-1]["content"][0]


def test_runs_tool_and_returns_final_answer(tmp_path: Path) -> None:
    client = FakeClient(tool_response("extract_info", {"paper_id": "x1"}), text_response("Done."))

    answer = make_chatbot(client, tmp_path).ask("Tell me about x1")

    assert answer == "Done."
    result = last_tool_result(client)
    assert result["tool_use_id"] == "call_1"
    assert result["content"] == "No saved information for paper x1."
    assert "is_error" not in result


def test_tool_failure_is_returned_as_error(tmp_path: Path) -> None:
    client = FakeClient(
        tool_response("search_papers", {"topic": "physics", "max_results": 50}),
        text_response("Sorry."),
    )

    make_chatbot(client, tmp_path).ask("Find physics papers")

    result = last_tool_result(client)
    assert result["is_error"] is True
    assert "max_results" in result["content"]


def test_unknown_tool_is_returned_as_error(tmp_path: Path) -> None:
    client = FakeClient(tool_response("delete_everything", {}), text_response("Ok."))

    make_chatbot(client, tmp_path).ask("Hi")

    assert last_tool_result(client)["is_error"] is True


def test_model_cannot_override_paper_dir(tmp_path: Path) -> None:
    other_dir = tmp_path / "elsewhere"
    client = FakeClient(
        tool_response("search_papers", {"topic": "physics", "paper_dir": str(other_dir)}),
        text_response("Ok."),
    )

    make_chatbot(client, tmp_path / "papers").ask("Hi")

    result = last_tool_result(client)
    assert result["is_error"] is True
    assert "paper_dir" in result["content"]
    assert not other_dir.exists()


def test_stops_after_max_tool_rounds(tmp_path: Path) -> None:
    client = FakeClient(tool_response("extract_info", {"paper_id": "x1"}))

    answer = make_chatbot(client, tmp_path).ask("Loop forever")

    assert len(client.requests) == MAX_TOOL_ROUNDS
    assert "Stopped after" in answer


def test_reports_stop_reason_when_there_is_no_text(tmp_path: Path) -> None:
    client = FakeClient(text_response("", stop_reason="refusal"))

    assert make_chatbot(client, tmp_path).ask("Hi") == "No answer (stop reason: refusal)."
