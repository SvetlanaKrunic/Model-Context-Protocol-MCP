"""Command-line entry point: an interactive research chatbot."""

from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import AsyncExitStack

import anthropic
import anyio.to_thread
from mcp import Client, StdioServerParameters

from research_assistant import __version__
from research_assistant.chatbot import Chatbot
from research_assistant.config import ConfigError, Settings, load_settings

EXIT_COMMANDS = {"quit", "exit"}

logger = logging.getLogger(__name__)


def server_params(settings: Settings) -> StdioServerParameters:
    """Launch the research server with this interpreter and this process's settings.

    The stdio client passes only a safe subset of the environment to the server, so the
    settings it needs are handed over explicitly.
    """
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "research_assistant.server"],
        env={"PAPER_DIR": str(settings.paper_dir), "LOG_LEVEL": settings.log_level},
    )


def main() -> int:
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info("Research assistant %s ready (model: %s)", __version__, settings.model)
    try:
        return asyncio.run(run(settings))
    except KeyboardInterrupt:
        print()
        return 0


async def run(settings: Settings) -> int:
    """Connect to the research server and chat until the user quits."""
    anthropic_client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
    async with AsyncExitStack() as stack:
        try:
            mcp_client = await stack.enter_async_context(Client(server_params(settings)))
            chatbot = await Chatbot.create(anthropic_client, settings.model, mcp_client)
        except Exception as exc:
            logger.debug("Server start failed", exc_info=True)
            print(f"Could not start the research server: {exc}", file=sys.stderr)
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
