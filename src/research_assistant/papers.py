"""Search arXiv and keep paper metadata on disk, one JSON file per topic."""

from __future__ import annotations

import json
import logging
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

import arxiv

MAX_RESULTS_LIMIT = 20
INFO_FILENAME = "papers_info.json"

logger = logging.getLogger(__name__)

# One shared client, because arxiv enforces its delay between requests per client instance.
_DEFAULT_CLIENT = arxiv.Client()
# The MCP server runs tool calls in worker threads; searches must not interleave their
# read-merge-write of an index or their requests to arXiv.
# shortcut: the lock is per process, so two servers (Claude Desktop and the chatbot) searching
# the same topic at once can lose each other's papers; add a file lock if that becomes common.
_SEARCH_LOCK = threading.Lock()

PaperIndex = dict[str, dict[str, Any]]


def topic_slug(topic: str) -> str:
    """Turn a free-form topic into a safe directory name.

    Topics come from the model, so anything outside `[a-z0-9]` is replaced to rule out
    path traversal and names that are invalid on some file systems.
    """
    slug = re.sub(r"[^a-z0-9]+", "_", topic.strip().lower()).strip("_")
    if not slug:
        raise ValueError("topic must not be empty")
    return slug


def search_papers(
    topic: str,
    max_results: int = 5,
    *,
    paper_dir: Path,
    client: arxiv.Client | None = None,
) -> list[str]:
    """Search arXiv for a topic, store the results, and return their short paper IDs."""
    if not 1 <= max_results <= MAX_RESULTS_LIMIT:
        raise ValueError(f"max_results must be between 1 and {MAX_RESULTS_LIMIT}")
    info_path = paper_dir / topic_slug(topic) / INFO_FILENAME

    search = arxiv.Search(query=topic, max_results=max_results)
    with _SEARCH_LOCK:
        results = list((client or _DEFAULT_CLIENT).results(search))

        papers = _load_index(info_path)
        paper_ids = []
        for result in results:
            paper_id = result.get_short_id()
            papers[paper_id] = {
                "title": result.title,
                "authors": [author.name for author in result.authors],
                "summary": result.summary,
                "pdf_url": result.pdf_url,
                "published": result.published.date().isoformat(),
            }
            paper_ids.append(paper_id)

        _save_index(info_path, papers)
    logger.info("Stored %d papers for topic %r in %s", len(paper_ids), topic, info_path)
    return paper_ids


def extract_info(paper_id: str, *, paper_dir: Path) -> str:
    """Return the stored metadata of a paper as JSON, searching across all topics."""
    for info_path in sorted(paper_dir.glob(f"*/{INFO_FILENAME}")):
        paper = _load_index(info_path).get(paper_id)
        if paper is not None:
            return json.dumps(paper, indent=2, ensure_ascii=False)
    return f"No saved information for paper {paper_id}."


def list_topics(paper_dir: Path) -> list[str]:
    """Return the topics that have stored papers, sorted by name."""
    return sorted(path.parent.name for path in paper_dir.glob(f"*/{INFO_FILENAME}"))


def load_topic(topic: str, *, paper_dir: Path) -> PaperIndex:
    """Return the stored papers of a topic, keyed by paper ID; empty when there are none."""
    return _load_index(paper_dir / topic_slug(topic) / INFO_FILENAME)


def _load_index(path: Path) -> PaperIndex:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (json.JSONDecodeError, UnicodeDecodeError):
        corrupt_path = path.with_name(path.name + ".corrupt")
        path.replace(corrupt_path)
        logger.warning("Moved unreadable paper index %s to %s", path, corrupt_path)
        return {}
    return data if isinstance(data, dict) else {}


def _save_index(path: Path, papers: PaperIndex) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a uniquely named sibling first: an interrupted write never truncates the
    # index, and two server processes never write the same temporary file.
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    ) as tmp:
        tmp.write(json.dumps(papers, indent=2, ensure_ascii=False))
    try:
        Path(tmp.name).replace(path)
    except OSError:
        Path(tmp.name).unlink(missing_ok=True)
        raise
