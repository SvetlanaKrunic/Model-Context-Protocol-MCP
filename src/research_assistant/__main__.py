"""Command-line entry point: an interactive research chatbot."""

from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import AsyncExitStack
from pathlib import Path

import anthropic
import anyio.to_thread
from mcp import StdioServerParameters

from research_assistant import __version__
from research_assistant.chatbot import Chatbot
from research_assistant.config import ConfigError, Settings, load_settings
from research_assistant.servers import CONFIG_FILENAME, connect_all, load_server_config

EXIT_COMMANDS = {"quit", "exit"}

logger = logging.getLogger(__name__)


def main() -> int:
    try:
        settings = load_settings()
        servers = load_server_config(
            Path(CONFIG_FILENAME),
            {"PAPER_DIR": str(settings.paper_dir), "LOG_LEVEL": settings.log_level},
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
    print("Ask about research papers. Type 'quit' to exit.")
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
        try:
            print(await chatbot.ask(query))
        except anthropic.AuthenticationError:
            print("Authentication failed. Check ANTHROPIC_API_KEY.", file=sys.stderr)
            return 1
        except anthropic.APIError as exc:
            logger.error("Claude API request failed: %s", exc)
            print("The request to Claude failed. Please try again.", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
