"""Chatbot that answers research questions with tools served by an MCP server."""

from __future__ import annotations

import json
import logging

import anthropic
from anthropic.lib.tools.mcp import mcp_content
from anthropic.types import MessageParam, ToolParam, ToolResultBlockParam, ToolUseBlock
from mcp import Client

MAX_TOKENS = 16000
MAX_TOOL_ROUNDS = 10

logger = logging.getLogger(__name__)


class Chatbot:
    """Answers one query at a time, running tool calls until Claude gives a final answer."""

    def __init__(
        self,
        anthropic_client: anthropic.AsyncAnthropic,
        model: str,
        mcp_client: Client,
        tools: list[ToolParam],
    ) -> None:
        self._anthropic = anthropic_client
        self._model = model
        self._mcp = mcp_client
        self._tools = tools

    @classmethod
    async def create(
        cls, anthropic_client: anthropic.AsyncAnthropic, model: str, mcp_client: Client
    ) -> Chatbot:
        """Build a chatbot that offers Claude every tool the connected MCP server lists."""
        listed = (await mcp_client.list_tools()).tools
        tools: list[ToolParam] = [
            {
                "name": tool.name,
                "description": tool.description or "",
                "input_schema": tool.input_schema,
            }
            for tool in listed
        ]
        logger.info("Loaded MCP tools: %s", ", ".join(tool["name"] for tool in tools))
        return cls(anthropic_client, model, mcp_client, tools)

    async def ask(self, query: str) -> str:
        """Return Claude's answer to a query. API errors propagate to the caller."""
        messages: list[MessageParam] = [{"role": "user", "content": query}]
        for _ in range(MAX_TOOL_ROUNDS):
            response = await self._anthropic.messages.create(
                model=self._model, max_tokens=MAX_TOKENS, tools=self._tools, messages=messages
            )
            if response.stop_reason != "tool_use":
                text = "".join(block.text for block in response.content if block.type == "text")
                return text or f"No answer (stop reason: {response.stop_reason})."

            # The full content goes back, thinking blocks included, as the API requires.
            messages.append({"role": "assistant", "content": response.content})
            results = [
                await self._run_tool(block)
                for block in response.content
                if block.type == "tool_use"
            ]
            messages.append({"role": "user", "content": results})
        return f"Stopped after {MAX_TOOL_ROUNDS} tool rounds without a final answer."

    async def _run_tool(self, block: ToolUseBlock) -> ToolResultBlockParam:
        logger.info("Calling tool %s with %s", block.name, block.input)
        try:
            result = await self._mcp.call_tool(block.name, block.input)
            content = [mcp_content(item) for item in result.content]
            if not content and result.structured_content is not None:
                content = [{"type": "text", "text": json.dumps(result.structured_content)}]
        # A crashed server, a protocol error or unsupported content goes back to Claude
        # so it can recover instead of ending the chat.
        except Exception as exc:
            logger.warning("Tool %s failed: %s", block.name, exc)
            return {
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": f"{type(exc).__name__}: {exc}",
                "is_error": True,
            }
        return {
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": content,
            "is_error": bool(result.is_error),
        }
