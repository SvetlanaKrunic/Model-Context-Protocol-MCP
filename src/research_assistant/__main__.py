"""Command-line entry point."""

from __future__ import annotations

import logging
import sys

from research_assistant import __version__
from research_assistant.config import ConfigError, load_settings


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
    logging.getLogger(__name__).info(
        "Research assistant %s ready (model: %s)", __version__, settings.model
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
