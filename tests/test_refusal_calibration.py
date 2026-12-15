"""Tests for refusal rule v2 calibration, synthetic score vectors, determinism, and easy smoke."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from codeqa.answerer import should_refuse
from codeqa.eval import evaluate_retrieval, load_eval_cases, wilson_ci
from codeqa.models import Chunk, RetrievalResult


def _chunk(symbol: str = "verify_hmac", content: str = "def verify_hmac(): pass") -> Chunk:
    return Chunk(
        chunk_id=f"c-{symbol}",
        file_path="webhooks.py",
        start_line=1,
        end_line=2,
        kind="function",
        symbol=symbol,
        qualified_name=symbol,
        content=content,
    )


@pytest.mark.parametrize(
    "scores,question,score_thr,margin_thr,min_overlap,expected_refuse",
    [
        pytest.param([], "How does auth work?", 0.38, 0.0, 0, True, id="empty_results"),
        pytest.param([0.30, 0.10], "How does auth work?", 0.38, 0.0, 0, True, id="below_score_thr"),
        pytest.param(
            [0.45, 0.10], "How does auth work?", 0.38, 0.0, 0, False, id="above_score_thr"
        ),
        pytest.param(
            [0.45, 0.44], "How does auth work?", 0.38, 0.03, 0, True, id="margin_too_small"
        ),
        pytest.param(
            [0.45, 0.40], "How does auth work?", 0.38, 0.03, 0, False, id="margin_sufficient"
        ),
        pytest.param(
            [0.50, 0.10],
            "Kubernetes Helm autoscaling",
            0.38,
            0.0,
            1,
            True,
            id="lexical_overlap_zero",
        ),
        pytest.param(
            [0.50, 0.10],
            "How does verify_hmac work?",
            0.38,
            0.0,
            1,
            False,
            id="lexical_overlap_sufficient",
        ),
    ],
)
def test_should_refuse_synthetic_score_vectors(
    scores: list[float],
    question: str,
    score_thr: float,
    margin_thr: float,
    min_overlap: int,
    expected_refuse: bool,
) -> None:
    results = [
        RetrievalResult(
            chunk=_chunk(
                symbol="verify_hmac" if (i == 0 and "verify_hmac" in question) else f"sym_{i}"
            ),
            score=sc,
            bm25_score=sc,
            tfidf_score=sc,
            symbol_score=0.0,
        )
        for i, sc in enumerate(scores)
    ]
    assert (
        should_refuse(
            question,
            results,
            score_threshold=score_thr,
            margin_threshold=margin_thr,
            min_lexical_overlap=min_overlap,
        )
        is expected_refuse
    )


def test_eval_determinism_and_easy_set_not_worse(tmp_path: Path) -> None:
    easy_repo = tmp_path / "sample_repo"
    shutil.copytree(Path("examples/sample_repo"), easy_repo)
    easy_cases = load_eval_cases(Path("examples/eval_questions.json"))
    easy_res = evaluate_retrieval(easy_repo, easy_cases)
    assert easy_res.hit_at_1 == 1.0
    assert easy_res.hit_at_3 == 1.0
    assert easy_res.mrr == 1.0
    assert easy_res.false_refusal_rate == 0.0

    hard_repo = tmp_path / "sample_repo_v2"
    shutil.copytree(Path("examples/sample_repo_v2"), hard_repo)
    final_cases = load_eval_cases(Path("examples/eval_questions_hard_final.json"))
    r1 = evaluate_retrieval(hard_repo, final_cases)
    r2 = evaluate_retrieval(hard_repo, final_cases)
    assert r1.model_dump(exclude={"cases"}) == r2.model_dump(exclude={"cases"})


@pytest.mark.parametrize(
    ("k", "n", "exp_lo", "exp_hi"),
    [
        pytest.param(0, 20, 0.0, 0.1611, id="0_of_20"),
        pytest.param(20, 20, 0.8389, 1.0, id="20_of_20"),
        pytest.param(7, 10, 0.3968, 0.8922, id="7_of_10"),
        pytest.param(1, 21, 0.0085, 0.2267, id="1_of_21"),
    ],
)
def test_wilson_ci_known_values(k: int, n: int, exp_lo: float, exp_hi: float) -> None:
    lo, hi = wilson_ci(k, n)
    assert lo == pytest.approx(exp_lo, abs=1e-4)
    assert hi == pytest.approx(exp_hi, abs=1e-4)
