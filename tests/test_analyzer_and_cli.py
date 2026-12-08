"""Tests for static explain, untested heuristic, and all Typer CLI commands."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from codeqa.analyzer import explain_target, find_untested_symbols
from codeqa.cli import app
from codeqa.store import index_repository

runner = CliRunner()


@pytest.fixture()
def project_dir(tmp_path: Path) -> Path:
    repo = tmp_path / "proj"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()

    (repo / "pkg" / "core.py").write_text(
        '''"""Core utilities."""

import json
from pathlib import Path


def parse_item(raw: str) -> dict:
    """Parse JSON string into a dict."""
    return json.loads(raw)


def orphan_helper(x: int) -> int:
    """Never called by tests."""
    if x < 0:
        raise ValueError("negative")
    return x * 2


def _private_impl() -> int:
    return 0
''',
        encoding="utf-8",
    )
    (repo / "pkg" / "caller.py").write_text(
        '''"""Caller module."""

from pkg.core import parse_item


def load_file(p: Path) -> dict:
    return parse_item(p.read_text())
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_core.py").write_text(
        '''from pkg.core import parse_item


def test_parse_item():
    assert parse_item('{"a": 1}') == {"a": 1}
''',
        encoding="utf-8",
    )
    return repo


def test_explain_symbol_and_file(project_dir: Path) -> None:
    index_repository(project_dir)

    sym_res = explain_target(project_dir, "parse_item")
    assert sym_res.found is True
    assert sym_res.file_path == "pkg/core.py"
    assert sym_res.signature == "def parse_item(raw: str) -> dict"
    assert sym_res.docstring == "Parse JSON string into a dict."
    assert "json" in sym_res.imports
    assert "pathlib.Path" in sym_res.imports
    assert any("pkg/caller.py:7 (call)" in c for c in sym_res.callers)

    file_res = explain_target(project_dir, "pkg/core.py")
    assert file_res.found is True
    assert file_res.kind == "module"
    assert file_res.docstring == "Core utilities."

    missing = explain_target(project_dir, "nonexistent_symbol")
    assert missing.found is False


def test_untested_heuristic_identifies_unreferenced_public_symbols(project_dir: Path) -> None:
    index_repository(project_dir)
    report = find_untested_symbols(project_dir)

    assert "heuristic" in report.label.lower()
    untested_names = {u.symbol for u in report.untested_symbols}
    assert "orphan_helper" in untested_names
    assert "load_file" in untested_names
    assert "parse_item" not in untested_names
    assert "_private_impl" not in untested_names

    orphan = next(u for u in report.untested_symbols if u.symbol == "orphan_helper")
    assert any("exception" in s.lower() for s in orphan.suggested_tests)


def test_cli_full_happy_path_workflow(project_dir: Path) -> None:
    res_idx = runner.invoke(app, ["index", str(project_dir)])
    assert res_idx.exit_code == 0
    assert "added=3" in res_idx.output

    res_ask = runner.invoke(
        app, ["ask", "where is parse_item defined", "--path", str(project_dir)]
    )
    assert res_ask.exit_code == 0
    assert "extractive, no LLM" in res_ask.output
    assert "pkg/core.py:7-9 (parse_item)" in res_ask.output

    res_exp = runner.invoke(app, ["explain", "parse_item", "--path", str(project_dir)])
    assert res_exp.exit_code == 0
    assert "Signature: def parse_item(raw: str) -> dict" in res_exp.output
    assert "pkg/caller.py:7 (call)" in res_exp.output

    res_unt = runner.invoke(app, ["untested", "--path", str(project_dir)])
    assert res_unt.exit_code == 0
    assert "heuristic" in res_unt.output.lower()
    assert "orphan_helper" in res_unt.output

    res_stats = runner.invoke(app, ["stats", "--path", str(project_dir)])
    assert res_stats.exit_code == 0
    assert "Files: 3" in res_stats.output


@pytest.mark.parametrize(
    ("args", "expected_exit"),
    [
        (["index", "Z:/does_not_exist_codeqa_123"], 1),
        (["ask", "   "], 2),
        (["ask", "hello", "--path", "{unindexed}"], 1),
        (["explain", "unknown_sym", "--path", "{indexed}"], 1),
        (["explain", "../escape.py", "--path", "{indexed}"], 1),
        (["untested", "--path", "{unindexed}"], 1),
        (["stats", "--path", "{unindexed}"], 1),
    ],
    ids=[
        "index-missing-dir",
        "ask-empty-question",
        "ask-unindexed-dir",
        "explain-unknown-symbol",
        "explain-traversal-refused",
        "untested-unindexed-dir",
        "stats-unindexed-dir",
    ],
)
def test_cli_error_exit_codes(
    tmp_path: Path, project_dir: Path, args: list[str], expected_exit: int
) -> None:
    unindexed = tmp_path / "empty_repo"
    unindexed.mkdir()
    index_repository(project_dir)

    resolved_args = [
        arg.replace("{unindexed}", str(unindexed)).replace("{indexed}", str(project_dir))
        for arg in args
    ]
    res = runner.invoke(app, resolved_args)
    assert res.exit_code == expected_exit
