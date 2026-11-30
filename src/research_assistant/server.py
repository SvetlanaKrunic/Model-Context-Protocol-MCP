"""MCP server that exposes the paper tools over stdio."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from research_assistant import papers
from research_assistant.config import ConfigError, load_settings

SERVER_NAME = "research"


def create_server(paper_dir: Path) -> MCPServer:
    """Build the research server; `paper_dir` is fixed here and never exposed to clients."""
    server = MCPServer(SERVER_NAME)

    @server.tool()
    def search_papers(
        topic: Annotated[str, Field(description="The topic to search for.")],
        max_results: Annotated[int, Field(description="Number of papers to return (1-20).")] = 5,
    ) -> list[str]:
        """Search arXiv for papers on a topic, store their metadata, and return the IDs of
        the papers found."""
        try:
            return papers.search_papers(topic, max_results, paper_dir=paper_dir)
        except ValueError as exc:
            # The SDK hides the text of unexpected exceptions; invalid input must reach the model.
            raise ToolError(str(exc)) from exc

    @server.tool()
    def extract_info(
        paper_id: Annotated[str, Field(description="The arXiv ID of the paper.")],
    ) -> str:
        """Return the stored metadata of a paper found by an earlier search."""
        return papers.extract_info(paper_id, paper_dir=paper_dir)

    return server


def main() -> int:
    try:
        settings = load_settings(require_api_key=False)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    # stdout carries the MCP protocol, so logs must go to stderr.
    logging.basicConfig(
        level=settings.log_level,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    create_server(settings.paper_dir).run("stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
