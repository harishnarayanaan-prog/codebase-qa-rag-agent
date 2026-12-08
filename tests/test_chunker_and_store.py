"""Tests for AST Python chunking, line-window fallback, and persistent incremental store."""

from __future__ import annotations

from pathlib import Path

import pytest

from codeqa.chunker import chunk_file, chunk_python_source, chunk_text_fallback
from codeqa.store import index_repository, load_index

SAMPLE_PYTHON = '''"""Sample module docstring."""

import os
from pathlib import Path


def plain_func(x: int) -> int:
    """Add one."""
    return x + 1


@staticmethod
def _helper():
    pass


def _make_dec():
    return lambda fn: fn


@_make_dec()
async def async_fetch(url: str) -> str:
    """Fetch async."""
    return url


class Outer:
    """Outer class."""

    def method_one(self) -> None:
        return None

    class Inner:
        """Nested inner class."""

        async def compute(self, val: int) -> int:
            return val * 2
'''


@pytest.mark.parametrize(
    ("qualified_name", "expected_kind", "expected_start", "expected_end"),
    [
        ("plain_func", "function", 7, 9),
        ("async_fetch", "async_function", 21, 24),
        ("Outer", "class", 27, 37),
        ("Outer.method_one", "method", 30, 31),
        ("Outer.Inner", "class", 33, 37),
        ("Outer.Inner.compute", "async_method", 36, 37),
    ],
    ids=[
        "top-level-function",
        "decorated-async-function",
        "outer-class",
        "class-method",
        "nested-inner-class",
        "nested-async-method",
    ],
)
def test_python_ast_chunk_boundaries_and_lines(
    qualified_name: str,
    expected_kind: str,
    expected_start: int,
    expected_end: int,
) -> None:
    chunks = chunk_python_source("pkg/sample.py", SAMPLE_PYTHON)
    by_qname = {c.qualified_name: c for c in chunks}

    assert "pkg.sample" in by_qname
    mod = by_qname["pkg.sample"]
    assert mod.kind == "module"
    assert mod.imports == ["os", "pathlib.Path"]
    assert mod.docstring == "Sample module docstring."

    assert qualified_name in by_qname
    chunk = by_qname[qualified_name]
    assert chunk.kind == expected_kind
    assert chunk.start_line == expected_start
    assert chunk.end_line == expected_end
    assert chunk.is_fallback is False


def test_decorated_function_includes_decorator_lines() -> None:
    src = "@first_dec\n@second_dec('arg')\ndef target():\n    return 42\n"
    chunks = chunk_python_source("dec.py", src)
    fn = next(c for c in chunks if c.symbol == "target")
    assert fn.start_line == 1
    assert fn.end_line == 4
    assert fn.content.startswith("@first_dec")


def test_syntax_error_python_falls_back_without_crashing() -> None:
    broken = "def broken(:\n    x = [\n    return 1\n"
    chunks = chunk_file(Path("broken.py"), broken, window_lines=2, overlap_lines=1)
    assert len(chunks) >= 1
    assert all(c.is_fallback for c in chunks)
    assert chunks[0].kind == "text"
    assert chunks[0].start_line == 1


@pytest.mark.parametrize(
    ("num_lines", "window", "overlap", "expected_ranges"),
    [
        (5, 3, 1, [(1, 3), (3, 5)]),
        (6, 4, 2, [(1, 4), (3, 6)]),
        (2, 10, 2, [(1, 2)]),
    ],
    ids=["five-lines-win3-ov1", "six-lines-win4-ov2", "short-file-single-window"],
)
def test_fallback_line_window_chunking(
    num_lines: int,
    window: int,
    overlap: int,
    expected_ranges: list[tuple[int, int]],
) -> None:
    text = "\n".join(f"line {i}" for i in range(1, num_lines + 1))
    chunks = chunk_text_fallback("notes.md", text, window_lines=window, overlap_lines=overlap)
    assert [(c.start_line, c.end_line) for c in chunks] == expected_ranges
    assert all(c.is_fallback for c in chunks)


def test_fallback_invalid_window_params_raise() -> None:
    with pytest.raises(ValueError):
        chunk_text_fallback("a.txt", "hello", window_lines=0, overlap_lines=0)
    with pytest.raises(ValueError):
        chunk_text_fallback("a.txt", "hello", window_lines=5, overlap_lines=5)


def test_persistent_and_incremental_indexing(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (repo / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")

    # Initial index
    r1 = index_repository(repo)
    assert (r1.added, r1.updated, r1.deleted, r1.unchanged) == (2, 0, 0, 0)
    assert r1.total_files == 2
    assert (repo / ".codeqa" / "metadata.json").is_file()
    assert (repo / ".codeqa" / "chunks.json").is_file()

    # Second run with no changes
    r2 = index_repository(repo)
    assert (r2.added, r2.updated, r2.deleted, r2.unchanged) == (0, 0, 0, 2)

    # Modify a.py, delete b.py, add c.py
    (repo / "a.py").write_text("def alpha():\n    return 99\n", encoding="utf-8")
    (repo / "b.py").unlink()
    (repo / "c.py").write_text("def gamma():\n    return 3\n", encoding="utf-8")

    r3 = index_repository(repo)
    assert (r3.added, r3.updated, r3.deleted, r3.unchanged) == (1, 1, 1, 0)
    assert r3.total_files == 2

    meta, chunks = load_index(repo)
    assert meta.file_count == 2
    assert "b.py" not in meta.files
    assert any(c.symbol == "gamma" for c in chunks)
    assert not any(c.symbol == "beta" for c in chunks)
