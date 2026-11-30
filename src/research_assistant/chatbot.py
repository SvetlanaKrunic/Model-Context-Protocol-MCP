"""Chatbot that answers research questions with tools, prompts and resources of MCP servers."""

from __future__ import annotations

import json
import logging

import anthropic
from anthropic.lib.tools.mcp import mcp_content, mcp_message
from anthropic.types import MessageParam, ToolParam, ToolResultBlockParam, ToolUseBlock
from mcp import Client
from mcp.types import Prompt

from research_assistant.config import ConfigError

MAX_TOKENS = 16000
MAX_TOOL_ROUNDS = 10

logger = logging.getLogger(__name__)


class Chatbot:
    """Answers one query at a time, running tool calls until Claude gives a final answer."""

    def __init__(self, anthropic_client: anthropic.AsyncAnthropic, model: str) -> None:
        self._anthropic = anthropic_client
        self._model = model
        self._tools: list[ToolParam] = []
        self._tool_clients: dict[str, Client] = {}
        self._prompts: dict[str, tuple[Prompt, Client]] = {}
        self._resource_clients: dict[str, Client] = {}
        self._template_clients: dict[str, Client] = {}
        self._owners: dict[tuple[str, str], str] = {}

    @classmethod
    async def create(
        cls, anthropic_client: anthropic.AsyncAnthropic, model: str, clients: dict[str, Client]
    ) -> Chatbot:
        """Build a chatbot that uses the tools, prompts and resources of every server.

        `clients` maps server names to connected clients. Raises `ConfigError` when two
        servers provide a tool or a prompt with the same name.
        """
        chatbot = cls(anthropic_client, model)
        for server_name, client in clients.items():
            await chatbot._add_server(server_name, client)
        logger.info("Loaded MCP tools: %s", ", ".join(chatbot._tool_clients))
        return chatbot

    def list_prompts(self) -> list[Prompt]:
        """Return the prompts of all connected servers."""
        return [prompt for prompt, _ in self._prompts.values()]

    async def get_prompt_messages(self, name: str, arguments: dict[str, str]) -> list[MessageParam]:
        """Render a prompt on the server that provides it, as messages for Claude.

        Raises `LookupError` for an unknown prompt; server errors propagate as `MCPError`.
        """
        entry = self._prompts.get(name)
        if entry is None:
            raise LookupError(f"No server provides a prompt named {name!r}")
        result = await entry[1].get_prompt(name, arguments)
        return [mcp_message(message) for message in result.messages]

    async def read_resource(self, uri: str) -> str:
        """Return the text of a resource from the server that provides it.

        Raises `LookupError` when no server provides the URI; server errors propagate.
        """
        client = self._resource_clients.get(uri)
        if client is None:
            prefixes = [prefix for prefix in self._template_clients if uri.startswith(prefix)]
            if not prefixes:
                raise LookupError(f"No server provides {uri}")
            client = self._template_clients[max(prefixes, key=len)]
        result = await client.read_resource(uri)
        return "\n".join(getattr(item, "text", "[binary content]") for item in result.contents)

    async def ask(self, query: str | list[MessageParam]) -> str:
        """Return Claude's answer to a query or to prompt messages.

        API errors propagate to the caller.
        """
        messages: list[MessageParam] = (
            [{"role": "user", "content": query}] if isinstance(query, str) else list(query)
        )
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

    async def _add_server(self, server_name: str, client: Client) -> None:
        capabilities = client.server_capabilities
        if capabilities.tools is not None:
            for tool in (await client.list_tools()).tools:
                self._claim("tool", tool.name, server_name)
                self._tool_clients[tool.name] = client
                self._tools.append(
                    {
                        "name": tool.name,
                        "description": tool.description or "",
                        "input_schema": tool.input_schema,
                    }
                )
        if capabilities.prompts is not None:
            for prompt in (await client.list_prompts()).prompts:
                self._claim("prompt", prompt.name, server_name)
                self._prompts[prompt.name] = (prompt, client)
        if capabilities.resources is not None:
            for resource in (await client.list_resources()).resources:
                self._resource_clients[str(resource.uri)] = client
            templates = (await client.list_resource_templates()).resource_templates
            for template in templates:
                self._template_clients[template.uri_template.split("{", 1)[0]] = client

    def _claim(self, kind: str, name: str, server_name: str) -> None:
        owner = self._owners.setdefault((kind, name), server_name)
        if owner != server_name:
            raise ConfigError(f"{kind} {name!r} is provided by both {owner!r} and {server_name!r}")

    async def _run_tool(self, block: ToolUseBlock) -> ToolResultBlockParam:
        logger.info("Calling tool %s with %s", block.name, block.input)
        try:
            client = self._tool_clients.get(block.name)
            if client is None:
                raise ValueError(f"unknown tool {block.name!r}")
            result = await client.call_tool(block.name, block.input)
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
