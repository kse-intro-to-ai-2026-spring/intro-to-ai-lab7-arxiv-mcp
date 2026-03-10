import ast
import nbformat
import pytest
from datetime import datetime
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Custom loader — identical to grader_utils but with a mock `mcp` pre-injected
# so that @mcp.tool() decorators resolve without a running MCP server.
# The mock makes @mcp.tool() a plain identity decorator: it returns the
# function unchanged, so we can call search_arxiv / get_paper_details directly.
# ---------------------------------------------------------------------------

_KEEP = (
    ast.Import,
    ast.ImportFrom,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
)


def _load_lab(path: str = "lab.ipynb") -> ModuleType:
    mock_mcp = MagicMock()
    mock_mcp.tool.return_value = lambda f: f  # @mcp.tool() is identity decorator

    with open(path, encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    mod = ModuleType("lab")
    mod.mcp = mock_mcp

    for cell in nb.cells:
        if cell.cell_type != "code" or not cell.source.strip():
            continue
        try:
            tree = ast.parse(cell.source)
        except SyntaxError:
            continue
        tree.body = [n for n in tree.body if isinstance(n, _KEEP)]
        if not tree.body:
            continue
        ast.fix_missing_locations(tree)
        try:
            exec(compile(tree, path, "exec"), mod.__dict__)
        except Exception:
            continue

    return mod


hw = _load_lab("lab.ipynb")


# ---------------------------------------------------------------------------
# Helper — synthetic arxiv.Result-like object (no network needed)
# ---------------------------------------------------------------------------

def _make_mock_paper(
    title="Attention Is All You Need",
    authors=("Ashish Vaswani", "Noam Shazeer", "Niki Parmar"),
    published_str="2017-06-12",
    summary="The Transformer architecture dominates NLP tasks.",
    entry_id="http://arxiv.org/abs/1706.03762v7",
):
    return SimpleNamespace(
        title=title,
        authors=[SimpleNamespace(name=n) for n in authors],
        published=datetime.strptime(published_str, "%Y-%m-%d"),
        summary=summary,
        entry_id=entry_id,
    )


# ---------------------------------------------------------------------------
# Task 1 — format_paper  (2 points)  — pure Python, no network
# ---------------------------------------------------------------------------

def test_format_paper():
    assert hasattr(hw, "format_paper"), "Function 'format_paper' not found in lab.ipynb"

    paper = _make_mock_paper()
    result = hw.format_paper(paper)

    assert isinstance(result, str), (
        f"format_paper() must return str, got {type(result).__name__}"
    )

    for label in ("Title:", "Authors:", "Published:", "Summary:", "Link:"):
        assert label in result, f"Output is missing the '{label}' label"

    assert "Attention Is All You Need" in result, "Title missing from output"
    assert "Ashish Vaswani" in result, "Author name missing from output"
    assert "2017-06-12" in result, "Published date (YYYY-MM-DD) missing or wrong format"
    assert "The Transformer architecture" in result, "Summary text missing from output"
    assert "http://arxiv.org/abs/1706.03762" in result, "Link (entry_id) missing from output"

    # Second paper — catches hard-coded implementations
    paper2 = _make_mock_paper(
        title="BERT",
        authors=("Jacob Devlin", "Ming-Wei Chang"),
        published_str="2018-10-11",
        summary="BERT is a language model.",
        entry_id="http://arxiv.org/abs/1810.04805v2",
    )
    result2 = hw.format_paper(paper2)
    assert "Jacob Devlin" in result2, "format_paper must use paper.authors (not hard-coded names)"
    assert "2018-10-11" in result2, "format_paper must format paper.published as YYYY-MM-DD"
    assert "1810.04805" in result2, "format_paper must use paper.entry_id"


# ---------------------------------------------------------------------------
# Task 2 — search_arxiv  (2 points)  — arxiv.Client mocked, no network
# ---------------------------------------------------------------------------

def test_search_arxiv():
    assert hasattr(hw, "search_arxiv"), "Function 'search_arxiv' not found in lab.ipynb"
    assert hasattr(hw, "arxiv"), "arxiv module not imported in lab.ipynb"

    paper1 = _make_mock_paper("Title One", ["Alice"], "2025-01-10", "Summary one.", "http://arxiv.org/abs/2501.00001v1")
    paper2 = _make_mock_paper("Title Two", ["Bob"],   "2025-02-20", "Summary two.", "http://arxiv.org/abs/2502.00002v1")

    # --- single result: all format_paper fields must appear ---
    mock_client = MagicMock()
    mock_client.results.return_value = iter([paper1])

    with patch.object(hw.arxiv, "Client", return_value=mock_client):
        result = hw.search_arxiv("test query", max_results=1)

    assert isinstance(result, str), f"search_arxiv() must return str, got {type(result).__name__}"
    for label in ("Title:", "Authors:", "Published:", "Summary:", "Link:"):
        assert label in result, f"Result missing '{label}' — make sure format_paper() is called"
    assert "Title One" in result, "Paper title missing from output"
    assert "Alice" in result, "Author missing from output"
    assert "2025-01-10" in result, "Published date missing from output"
    assert "http://arxiv.org/abs/2501.00001" in result, "Link missing from output"

    # --- multiple results must be joined with '---' separator ---
    mock_client2 = MagicMock()
    mock_client2.results.return_value = iter([paper1, paper2])

    with patch.object(hw.arxiv, "Client", return_value=mock_client2):
        multi = hw.search_arxiv("test query", max_results=2)

    assert "Title One" in multi and "Title Two" in multi, "Both papers must appear in output"
    assert "---" in multi, "Multiple papers must be separated with '---'"

    # --- no results → must return a non-empty message, not crash ---
    mock_client3 = MagicMock()
    mock_client3.results.return_value = iter([])

    with patch.object(hw.arxiv, "Client", return_value=mock_client3):
        empty = hw.search_arxiv("nonexistent_topic", max_results=1)

    assert isinstance(empty, str), "search_arxiv() must return str even when no results"
    assert len(empty) > 0, "search_arxiv() must return a helpful message when no results"


# ---------------------------------------------------------------------------
# Task 3 — get_paper_details  (2 points)  — arxiv.Client mocked, no network
# ---------------------------------------------------------------------------

def test_get_paper_details():
    assert hasattr(hw, "get_paper_details"), "Function 'get_paper_details' not found in lab.ipynb"
    assert hasattr(hw, "arxiv"), "arxiv module not imported in lab.ipynb"

    # --- paper found: output must contain all format_paper fields ---
    paper = _make_mock_paper()
    mock_client = MagicMock()
    mock_client.results.return_value = iter([paper])

    with patch.object(hw.arxiv, "Client", return_value=mock_client):
        result = hw.get_paper_details("1706.03762")

    assert isinstance(result, str), f"get_paper_details() must return str, got {type(result).__name__}"
    assert "Attention Is All You Need" in result, "Title missing from output"
    assert "Ashish Vaswani" in result, "Author missing from output"
    assert "2017-06-12" in result, "Published date missing from output"
    assert "http://arxiv.org/abs/1706.03762" in result, "Link missing from output"

    # --- unknown paper ID (generator exhausted → StopIteration) → error string ---
    mock_client_empty = MagicMock()
    mock_client_empty.results.return_value = iter([])  # next() raises StopIteration

    with patch.object(hw.arxiv, "Client", return_value=mock_client_empty):
        bad = hw.get_paper_details("0000.00000")

    assert isinstance(bad, str), "get_paper_details() must return str for unknown IDs (not raise)"
    assert "Title:" not in bad, (
        "get_paper_details() must return an error/not-found message for an invalid ID, not a paper"
    )

