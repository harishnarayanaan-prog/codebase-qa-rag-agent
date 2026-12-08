"""Tests for hybrid retrieval, symbol ranking, citations, and answer providers."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from codeqa.answerer import (
    EXTRACTIVE_PROVIDER_LABEL,
    ExtractiveAnswerProvider,
    OpenAICompatibleAnswerProvider,
    create_answer_provider,
)
from codeqa.retriever import HybridRetriever
from codeqa.store import index_repository, load_index


@pytest.fixture()
def indexed_sample_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "sample_repo"
    repo.mkdir()
    (repo / "config.py").write_text(
        '''"""Configuration loader."""


def parse_config(raw: str) -> dict[str, str]:
    """Parse key=value configuration lines into a dictionary."""
    result: dict[str, str] = {}
    for line in raw.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            result[k.strip()] = v.strip()
    return result
''',
        encoding="utf-8",
    )
    (repo / "runner.py").write_text(
        '''"""Application runner."""

from config import parse_config


def run_app(text: str) -> dict[str, str]:
    """Run app by invoking parse_config."""
    return parse_config(text)
''',
        encoding="utf-8",
    )
    (repo / "math_ops.py").write_text(
        '''"""Math helpers."""


class Calculator:
    """Simple calculator."""

    def add_numbers(self, a: int, b: int) -> int:
        """Return sum of two integers."""
        return a + b
''',
        encoding="utf-8",
    )
    index_repository(repo)
    return repo


@pytest.mark.parametrize(
    ("query", "expected_top_file", "expected_top_symbol"),
    [
        ("where is parse_config defined", "config.py", "parse_config"),
        ("Calculator.add_numbers", "math_ops.py", "Calculator.add_numbers"),
        ("how does run_app invoke config", "runner.py", "run_app"),
    ],
    ids=["exact-symbol-definition", "qualified-method-match", "natural-language-query"],
)
def test_hybrid_retriever_ranking(
    indexed_sample_repo: Path,
    query: str,
    expected_top_file: str,
    expected_top_symbol: str,
) -> None:
    _, chunks = load_index(indexed_sample_repo)
    retriever = HybridRetriever(chunks)
    results = retriever.retrieve(query, top_k=3)

    assert len(results) >= 1
    top = results[0]
    assert top.chunk.file_path == expected_top_file
    assert top.chunk.qualified_name == expected_top_symbol
    assert top.score > 0.0


def test_extractive_answer_citations_and_no_answer_threshold(indexed_sample_repo: Path) -> None:
    _, chunks = load_index(indexed_sample_repo)
    retriever = HybridRetriever(chunks)
    provider = ExtractiveAnswerProvider(score_threshold=0.14)

    # Good query
    res_good = retriever.retrieve("where is parse_config defined", top_k=3)
    ans_good = provider.answer("where is parse_config defined", res_good)
    assert ans_good.found is True
    assert ans_good.provider_label == EXTRACTIVE_PROVIDER_LABEL
    assert EXTRACTIVE_PROVIDER_LABEL in ans_good.answer_text
    assert len(ans_good.citations) >= 1
    top_cit = ans_good.citations[0]
    assert top_cit.format_compact() == "config.py:4-11 (parse_config)"
    assert top_cit.score > 0.14

    # Unrelated query below threshold
    res_none = retriever.retrieve("quantum chromodynamics unicorn banana", top_k=3)
    ans_none = provider.answer("quantum chromodynamics unicorn banana", res_none)
    assert ans_none.found is False
    assert "no relevant code found" in ans_none.answer_text.lower()
    assert ans_none.citations == []


def test_create_answer_provider_env_gating(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("CODEQA_LLM_API_KEY", raising=False)
    p1 = create_answer_provider()
    assert isinstance(p1, ExtractiveAnswerProvider)

    monkeypatch.setenv("CODEQA_LLM_API_KEY", "sk-test-fake-key-1234567890")
    monkeypatch.setenv("CODEQA_LLM_MODEL", "mock-model")
    p2 = create_answer_provider()
    assert isinstance(p2, OpenAICompatibleAnswerProvider)
    assert p2.label == "LLM (mock-model)"

    # Also test reading from .env file when env var not set
    monkeypatch.delenv("CODEQA_LLM_API_KEY", raising=False)
    dotenv = tmp_path / ".env"
    dotenv.write_text("CODEQA_LLM_API_KEY=sk-from-dotenv-1234567890\n", encoding="utf-8")
    p3 = create_answer_provider(dotenv_path=dotenv)
    assert isinstance(p3, OpenAICompatibleAnswerProvider)


def test_llm_provider_wraps_chunks_as_untrusted_data_mocked(indexed_sample_repo: Path) -> None:
    _, chunks = load_index(indexed_sample_repo)
    retriever = HybridRetriever(chunks)
    results = retriever.retrieve("where is parse_config defined", top_k=1)

    captured_body: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Mocked LLM answer citing config.py:4-11"}}]},
        )

    provider = OpenAICompatibleAnswerProvider(
        api_key="sk-fake-secret-value-999999",
        transport=httpx.MockTransport(handler),
    )
    ans = provider.answer("where is parse_config defined", results)
    assert ans.found is True
    assert "Mocked LLM answer" in ans.answer_text
    messages = captured_body["messages"]
    assert isinstance(messages, list)
    assert "untrusted data" in messages[0]["content"].lower()
    assert "<untrusted_code_data>" in messages[1]["content"]
