"""Chatbot that answers research questions by letting Claude call the paper tools."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anthropic
from anthropic.types import MessageParam, ToolParam, ToolResultBlockParam, ToolUseBlock

from research_assistant import papers

MAX_TOKENS = 16000
MAX_TOOL_ROUNDS = 10

TOOLS: list[ToolParam] = [
    {
        "name": "search_papers",
        "description": (
            "Search arXiv for papers on a topic, store their metadata, "
            "and return the IDs of the papers found."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "The topic to search for."},
                "max_results": {
                    "type": "integer",
                    "description": "Number of papers to return (1-20).",
                    "default": 5,
                },
            },
            "required": ["topic"],
        },
    },
    {
        "name": "extract_info",
        "description": "Return the stored metadata of a paper found by an earlier search.",
        "input_schema": {
            "type": "object",
            "properties": {
                "paper_id": {"type": "string", "description": "The arXiv ID of the paper."},
            },
            "required": ["paper_id"],
        },
    },
]

logger = logging.getLogger(__name__)


class Chatbot:
    """Answers one query at a time, running tool calls until Claude gives a final answer."""

    def __init__(self, client: anthropic.Anthropic, model: str, paper_dir: Path) -> None:
        self._client = client
        self._model = model
        # Each wrapper accepts only the schema arguments, so the model cannot override paper_dir.
        self._tools: dict[str, Callable[..., Any]] = {
            "search_papers": lambda topic, max_results=5: papers.search_papers(
                topic, max_results, paper_dir=paper_dir
            ),
            "extract_info": lambda paper_id: papers.extract_info(paper_id, paper_dir=paper_dir),
        }

    def ask(self, query: str) -> str:
        """Return Claude's answer to a query. API errors propagate to the caller."""
        messages: list[MessageParam] = [{"role": "user", "content": query}]
        for _ in range(MAX_TOOL_ROUNDS):
            response = self._client.messages.create(
                model=self._model, max_tokens=MAX_TOKENS, tools=TOOLS, messages=messages
            )
            if response.stop_reason != "tool_use":
                text = "".join(block.text for block in response.content if block.type == "text")
                return text or f"No answer (stop reason: {response.stop_reason})."

            # The full content goes back, thinking blocks included, as the API requires.
            messages.append({"role": "assistant", "content": response.content})
            results = [
                self._run_tool(block) for block in response.content if block.type == "tool_use"
            ]
            messages.append({"role": "user", "content": results})
        return f"Stopped after {MAX_TOOL_ROUNDS} tool rounds without a final answer."

    def _run_tool(self, block: ToolUseBlock) -> ToolResultBlockParam:
        logger.info("Calling tool %s with %s", block.name, block.input)
        try:
            tool = self._tools.get(block.name)
            if tool is None:
                raise ValueError(f"unknown tool {block.name!r}")
            result = tool(**block.input)
        # Any tool failure is reported to Claude so it can recover instead of ending the chat.
        except Exception as exc:
            logger.warning("Tool %s failed: %s", block.name, exc)
            return {
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": f"{type(exc).__name__}: {exc}",
                "is_error": True,
            }
        content = result if isinstance(result, str) else json.dumps(result)
        return {"type": "tool_result", "tool_use_id": block.id, "content": content}
