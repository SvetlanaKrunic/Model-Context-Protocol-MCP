import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import arxiv
import pytest

from research_assistant.papers import INFO_FILENAME, extract_info, search_papers, topic_slug


def make_result(paper_id: str, title: str = "A Paper") -> SimpleNamespace:
    return SimpleNamespace(
        get_short_id=lambda: paper_id,
        title=title,
        authors=[SimpleNamespace(name="Ada Lovelace"), SimpleNamespace(name="Alan Turing")],
        summary="An abstract.",
        pdf_url=f"https://arxiv.org/pdf/{paper_id}",
        published=datetime(2024, 5, 17, 12, 30, tzinfo=UTC),
    )


class FakeClient:
    def __init__(self, results: list[SimpleNamespace]) -> None:
        self._results = results
        self.searches: list[arxiv.Search] = []

    def results(self, search: arxiv.Search) -> list[SimpleNamespace]:
        self.searches.append(search)
        return self._results


def run_search(topic: str, paper_dir: Path, client: FakeClient, max_results: int = 5) -> list[str]:
    fake: Any = client
    return search_papers(topic, max_results, paper_dir=paper_dir, client=fake)


@pytest.mark.parametrize(
    ("topic", "expected"),
    [
        ("Quantum Computing!", "quantum_computing"),
        ("  LLM agents  ", "llm_agents"),
        ("../../etc/passwd", "etc_passwd"),
    ],
)
def test_topic_slug(topic: str, expected: str) -> None:
    assert topic_slug(topic) == expected


@pytest.mark.parametrize("topic", ["", "   ", "!!!", "../"])
def test_topic_slug_rejects_empty(topic: str) -> None:
    with pytest.raises(ValueError, match="topic"):
        topic_slug(topic)


def test_search_stores_results_and_returns_ids(tmp_path: Path) -> None:
    client = FakeClient([make_result("2405.00001v1"), make_result("2405.00002v2")])

    ids = run_search("Quantum Computing", tmp_path, client, max_results=2)

    assert ids == ["2405.00001v1", "2405.00002v2"]
    assert client.searches[0].query == "Quantum Computing"
    assert client.searches[0].max_results == 2
    stored = json.loads((tmp_path / "quantum_computing" / INFO_FILENAME).read_text("utf-8"))
    assert stored["2405.00001v1"] == {
        "title": "A Paper",
        "authors": ["Ada Lovelace", "Alan Turing"],
        "summary": "An abstract.",
        "pdf_url": "https://arxiv.org/pdf/2405.00001v1",
        "published": "2024-05-17",
    }


def test_search_merges_with_existing_index(tmp_path: Path) -> None:
    run_search("physics", tmp_path, FakeClient([make_result("old", title="Old")]))
    run_search("physics", tmp_path, FakeClient([make_result("new", title="New")]))

    stored = json.loads((tmp_path / "physics" / INFO_FILENAME).read_text("utf-8"))
    assert set(stored) == {"old", "new"}


def test_search_moves_unreadable_index_aside(tmp_path: Path) -> None:
    info_path = tmp_path / "physics" / INFO_FILENAME
    info_path.parent.mkdir()
    info_path.write_text("{not json", encoding="utf-8")

    run_search("physics", tmp_path, FakeClient([make_result("p1")]))

    assert set(json.loads(info_path.read_text("utf-8"))) == {"p1"}
    corrupt_path = info_path.with_name(INFO_FILENAME + ".corrupt")
    assert corrupt_path.read_text("utf-8") == "{not json"


@pytest.mark.parametrize("max_results", [0, 21])
def test_search_rejects_out_of_range_max_results(tmp_path: Path, max_results: int) -> None:
    client = FakeClient([])

    with pytest.raises(ValueError, match="max_results"):
        run_search("physics", tmp_path, client, max_results=max_results)
    assert client.searches == []


def test_extract_info_finds_paper_across_topics(tmp_path: Path) -> None:
    run_search("physics", tmp_path, FakeClient([make_result("p1")]))
    run_search("biology", tmp_path, FakeClient([make_result("b1", title="Cells")]))

    assert json.loads(extract_info("b1", paper_dir=tmp_path))["title"] == "Cells"


def test_extract_info_reports_missing_paper(tmp_path: Path) -> None:
    expected = "No saved information for paper nope."
    assert extract_info("nope", paper_dir=tmp_path) == expected
    assert extract_info("nope", paper_dir=tmp_path / "missing") == expected


def test_search_leaves_no_temporary_files(tmp_path: Path) -> None:
    run_search("physics", tmp_path, FakeClient([make_result("p1")]))
    run_search("physics", tmp_path, FakeClient([make_result("p2")]))

    assert [path.name for path in (tmp_path / "physics").iterdir()] == [INFO_FILENAME]
