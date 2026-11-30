"""Command-line entry point: an interactive research chatbot."""

from __future__ import annotations

import logging
import sys

import anthropic

from research_assistant import __version__
from research_assistant.chatbot import Chatbot
from research_assistant.config import ConfigError, load_settings

EXIT_COMMANDS = {"quit", "exit"}

logger = logging.getLogger(__name__)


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

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    chatbot = Chatbot(client, settings.model, settings.paper_dir)
    print("Ask about research papers. Type 'quit' to exit.")
    try:
        while True:
            query = input("\nQuery: ").strip()
            if query.lower() in EXIT_COMMANDS:
                return 0
            if not query:
                continue
            try:
                print(chatbot.ask(query))
            except anthropic.AuthenticationError:
                print("Authentication failed. Check ANTHROPIC_API_KEY.", file=sys.stderr)
                return 1
            except anthropic.APIError as exc:
                logger.error("Claude API request failed: %s", exc)
                print("The request to Claude failed. Please try again.", file=sys.stderr)
    except (EOFError, KeyboardInterrupt):
        print()
        return 0


if __name__ == "__main__":
    sys.exit(main())
