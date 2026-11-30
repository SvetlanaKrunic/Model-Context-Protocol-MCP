"""MCP server that exposes the paper tools, resources and prompt over stdio."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError
from mcp.shared.exceptions import MCPError
from mcp.types import INVALID_PARAMS, ToolAnnotations
from pydantic import Field

from research_assistant import papers
from research_assistant.config import ConfigError, load_settings

SERVER_NAME = "research"


def create_server(paper_dir: Path) -> MCPServer:
    """Build the research server; `paper_dir` is fixed here and never exposed to clients."""
    server = MCPServer(SERVER_NAME)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=False, open_world_hint=True
        )
    )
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

    @server.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
    def extract_info(
        paper_id: Annotated[str, Field(description="The arXiv ID of the paper.")],
    ) -> str:
        """Return the stored metadata of a paper found by an earlier search."""
        return papers.extract_info(paper_id, paper_dir=paper_dir)

    @server.resource("papers://folders", mime_type="text/markdown")
    def folders() -> str:
        """List the topics that have stored papers."""
        topics = papers.list_topics(paper_dir)
        if not topics:
            return "# Topics\n\nNo topics yet."
        return "# Topics\n\n" + "\n".join(f"- {topic}" for topic in topics)

    @server.resource("papers://{topic}", mime_type="text/markdown")
    def topic_papers(topic: str) -> str:
        """Show every stored paper of a topic."""
        try:
            found = papers.load_topic(topic, paper_dir=paper_dir)
        except ValueError as exc:
            raise ResourceNotFoundError(str(exc)) from exc
        if not found:
            raise ResourceNotFoundError(
                f"No saved papers for topic {topic!r}. Search for it first."
            )
        return _topic_markdown(papers.topic_slug(topic), found)

    @server.prompt()
    def generate_search_prompt(topic: str, num_papers: int = 5) -> str:
        """Ask Claude to find papers on a topic and summarize them."""
        if not 1 <= num_papers <= papers.MAX_RESULTS_LIMIT:
            # Only MCPError keeps its message; the SDK replaces other prompt errors.
            raise MCPError(
                INVALID_PARAMS, f"num_papers must be between 1 and {papers.MAX_RESULTS_LIMIT}"
            )
        return (
            f"Search arXiv for {num_papers} papers about '{topic}' with the search_papers tool, "
            "then call extract_info for each paper ID it returns.\n\n"
            "For each paper, give its title, authors, publication date, main contribution "
            "and method.\n\n"
            "End with a short overview of the themes the papers share and the open questions "
            "they leave."
        )

    return server


def _topic_markdown(slug: str, index: papers.PaperIndex) -> str:
    sections = [f"# Papers on {slug}"]
    for paper_id, paper in index.items():
        # Files under paper_dir may be edited by hand or by other tools, so entries can be
        # malformed; skip or tolerate them instead of failing the whole topic.
        if not isinstance(paper, dict):
            continue
        authors = paper.get("authors", [])
        authors_text = ", ".join(map(str, authors)) if isinstance(authors, list) else str(authors)
        sections.append(
            f"## {paper.get('title', 'Untitled')}\n\n"
            f"- **Paper ID:** {paper_id}\n"
            f"- **Authors:** {authors_text}\n"
            f"- **Published:** {paper.get('published', 'unknown')}\n"
            f"- **PDF:** {paper.get('pdf_url', 'n/a')}\n\n"
            f"{paper.get('summary', '')}".rstrip()
        )
    return "\n\n".join(sections) + "\n"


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
