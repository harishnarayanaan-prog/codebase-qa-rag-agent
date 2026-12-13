"""Tests for retrieval evaluation on the committed synthetic sample repo."""

from __future__ import annotations

import shutil
from pathlib import Path

from codeqa.eval import EVAL_BENCHMARK_LABEL, evaluate_retrieval, load_eval_cases

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_REPO = REPO_ROOT / "examples" / "sample_repo"
QUESTIONS_FILE = REPO_ROOT / "examples" / "eval_questions.json"
SAMPLE_REPO_V2 = REPO_ROOT / "examples" / "sample_repo_v2"
HARD_QUESTIONS_FILE = REPO_ROOT / "examples" / "eval_questions_hard.json"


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


def test_hard_evaluation_dataset_with_unanswerable_and_cis(tmp_path: Path) -> None:
    total_bytes = sum(p.stat().st_size for p in SAMPLE_REPO_V2.rglob("*") if p.is_file())
    assert total_bytes < 60 * 1024

    cases = load_eval_cases(HARD_QUESTIONS_FILE)
    assert len(cases) >= 25
    assert sum(1 for c in cases if c.is_unanswerable) >= 5

    eval_copy = tmp_path / "sample_repo_v2"
    shutil.copytree(SAMPLE_REPO_V2, eval_copy)

    metrics = evaluate_retrieval(eval_copy, cases)
    assert metrics.label == EVAL_BENCHMARK_LABEL
    assert metrics.total_questions == len(cases)
    assert metrics.answerable_questions == 21
    assert metrics.unanswerable_questions == 7
    assert len(metrics.hit_at_1_ci) == 2
    assert len(metrics.hit_at_3_ci) == 2
    assert len(metrics.mrr_ci) == 2
    assert metrics.refusal_rate is not None
    assert 0.0 <= metrics.refusal_rate <= 1.0
    assert len(metrics.refusal_rate_ci) == 2
