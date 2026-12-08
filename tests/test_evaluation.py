"""Tests for retrieval evaluation on the committed synthetic sample repo."""

from __future__ import annotations

import shutil
from pathlib import Path

from codeqa.eval import EVAL_BENCHMARK_LABEL, evaluate_retrieval, load_eval_cases

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_REPO = REPO_ROOT / "examples" / "sample_repo"
QUESTIONS_FILE = REPO_ROOT / "examples" / "eval_questions.json"


def test_sample_repo_size_and_evaluation_metrics(tmp_path: Path) -> None:
    # Verify committed synthetic sample repo is under 20 KB
    total_bytes = sum(p.stat().st_size for p in SAMPLE_REPO.rglob("*") if p.is_file())
    assert total_bytes < 20 * 1024

    cases = load_eval_cases(QUESTIONS_FILE)
    assert len(cases) >= 15

    # Copy sample repo to tmp_path so .codeqa/ is never written inside examples/
    eval_copy = tmp_path / "sample_repo"
    shutil.copytree(SAMPLE_REPO, eval_copy)

    metrics = evaluate_retrieval(eval_copy, cases)
    assert metrics.label == EVAL_BENCHMARK_LABEL
    assert metrics.total_questions == len(cases)
    assert 0.0 <= metrics.hit_at_1 <= 1.0
    assert 0.0 <= metrics.hit_at_3 <= 1.0
    assert 0.0 <= metrics.mrr <= 1.0
    assert metrics.hit_at_3 >= metrics.hit_at_1
