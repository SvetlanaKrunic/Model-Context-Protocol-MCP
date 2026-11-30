"""Command-line entry point: an interactive research chatbot."""

from __future__ import annotations

import asyncio
import logging
import shlex
import sys
from contextlib import AsyncExitStack
from pathlib import Path

import anthropic
import anyio.to_thread
from anthropic.lib.tools.mcp import UnsupportedMCPValueError
from anthropic.types import MessageParam
from mcp import StdioServerParameters
from mcp.shared.exceptions import MCPError
from mcp.types import Prompt

from research_assistant import __version__
from research_assistant.chatbot import Chatbot
from research_assistant.config import ConfigError, Settings, load_settings
from research_assistant.servers import CONFIG_FILENAME, connect_all, load_server_config

EXIT_COMMANDS = {"quit", "exit"}
RESOURCE_SCHEME = "papers://"
HELP = (
    "Commands: @folders, @<topic>, /prompts, /prompt <name> key=value ..."
    ' (quote values with spaces: topic="quantum computing")'
)

logger = logging.getLogger(__name__)


def main() -> int:
    try:
        settings = load_settings()
        servers = load_server_config(
            Path(CONFIG_FILENAME),
            # MCP_TRANSPORT keeps a research server on stdio even if .env selects HTTP.
            {
                "PAPER_DIR": str(settings.paper_dir),
                "LOG_LEVEL": settings.log_level,
                "MCP_TRANSPORT": "stdio",
            },
        )
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info("Research assistant %s ready (model: %s)", __version__, settings.model)
    # The filesystem server refuses to start on a directory that does not exist yet.
    settings.paper_dir.mkdir(parents=True, exist_ok=True)
    try:
        return asyncio.run(run(settings, servers))
    except KeyboardInterrupt:
        print()
        return 0


async def run(settings: Settings, servers: dict[str, StdioServerParameters]) -> int:
    """Connect to the MCP servers and chat until the user quits."""
    anthropic_client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
    async with AsyncExitStack() as stack:
        clients = await connect_all(stack, servers)
        if not clients:
            print("No MCP server could be started.", file=sys.stderr)
            return 1
        try:
            chatbot = await Chatbot.create(anthropic_client, settings.model, clients)
        except ConfigError as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 1
        return await repl(chatbot)


async def repl(chatbot: Chatbot) -> int:
    print(f"Ask about research papers. Type 'quit' to exit.\n{HELP}")
    while True:
        try:
            # input() runs in a worker thread so the MCP connection keeps being served.
            line = await anyio.to_thread.run_sync(input, "\nQuery: ", abandon_on_cancel=True)
        except EOFError:
            print()
            return 0
        query = line.strip()
        if query.lower() in EXIT_COMMANDS:
            return 0
        if not query:
            continue

        request: str | list[MessageParam] = query
        try:
            if query.startswith("@"):
                print(await chatbot.read_resource(RESOURCE_SCHEME + query[1:]))
                continue
            if query == "/prompts":
                print(format_prompts(chatbot.list_prompts()))
                continue
            if query.startswith("/prompt "):
                name, arguments = parse_prompt_command(query)
                request = await chatbot.get_prompt_messages(name, arguments)
            elif query.startswith("/"):
                print(HELP, file=sys.stderr)
                continue
        except (ValueError, LookupError, MCPError, UnsupportedMCPValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            continue

        try:
            print(await chatbot.ask(request))
        except anthropic.AuthenticationError:
            print("Authentication failed. Check ANTHROPIC_API_KEY.", file=sys.stderr)
            return 1
        except anthropic.APIError as exc:
            logger.error("Claude API request failed: %s", exc)
            print("The request to Claude failed. Please try again.", file=sys.stderr)


def parse_prompt_command(line: str) -> tuple[str, dict[str, str]]:
    """Split `/prompt <name> key=value ...` into the prompt name and its arguments.

    Raises `ValueError` with a message for the user when the line is malformed.
    """
    lexer = shlex.shlex(line, posix=True)
    lexer.whitespace_split = True
    # Keep backslashes literal so Windows paths survive; quotes still group words.
    lexer.escape = ""
    tokens = list(lexer)
    if len(tokens) < 2 or tokens[0] != "/prompt":
        raise ValueError("usage: /prompt <name> key=value ...")
    arguments: dict[str, str] = {}
    for token in tokens[2:]:
        key, sep, value = token.partition("=")
        if not sep or not key:
            raise ValueError(f"prompt arguments must look like key=value, got {token!r}")
        arguments[key] = value
    return tokens[1], arguments


def format_prompts(prompts: list[Prompt]) -> str:
    """One line per prompt: `name(required, optional?) - description`."""
    if not prompts:
        return "No prompts available."
    lines = []
    for prompt in prompts:
        arguments = ", ".join(
            argument.name + ("" if argument.required else "?")
            for argument in prompt.arguments or []
        )
        lines.append(f"{prompt.name}({arguments}) - {prompt.description or ''}".rstrip(" -"))
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
