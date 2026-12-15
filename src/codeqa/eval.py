"""Retrieval evaluation harness (hit@1, hit@3, MRR) for codeqa."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from pydantic import BaseModel, Field

from codeqa.answerer import DEFAULT_SCORE_THRESHOLD, ExtractiveAnswerProvider
from codeqa.retriever import HybridRetriever
from codeqa.store import index_repository, load_index

EVAL_BENCHMARK_LABEL = "extractive retriever, small synthetic sample repo; not a general benchmark"


class EvalCase(BaseModel):
    """Single hand-written evaluation question and expected source target."""

    question: str
    expected_file: str | None = None
    expected_symbol: str | None = None
    is_unanswerable: bool = False


class EvalCaseResult(BaseModel):
    """Per-question evaluation outcome."""

    question: str
    expected: str
    is_unanswerable: bool = False
    refused: bool = False
    top_3: list[str] = Field(default_factory=list)
    reciprocal_rank: float = 0.0
    hit_1: bool = False
    hit_3: bool = False


class EvalMetrics(BaseModel):
    """Aggregated retrieval metrics across evaluation cases."""

    label: str = EVAL_BENCHMARK_LABEL
    total_questions: int
    answerable_questions: int = 0
    unanswerable_questions: int = 0
    hit_at_1: float
    hit_at_3: float
    mrr: float
    hit_at_1_ci: list[float] = Field(default_factory=list)
    hit_at_3_ci: list[float] = Field(default_factory=list)
    mrr_ci: list[float] = Field(default_factory=list)
    refusal_rate: float | None = None
    refusal_rate_ci: list[float] = Field(default_factory=list)
    false_refusal_rate: float | None = None
    false_refusal_rate_ci: list[float] = Field(default_factory=list)
    cases: list[EvalCaseResult] = Field(default_factory=list)


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    """Compute Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return []
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _bootstrap_ci(values: list[float], seed: int = 42, n_boot: int = 1000) -> list[float]:
    if not values:
        return []
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return [round(lo, 4), round(hi, 4)]


def load_eval_cases(questions_path: Path) -> list[EvalCase]:
    """Load evaluation questions from JSON file."""
    raw = json.loads(questions_path.read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in raw]


def evaluate_retrieval(
    repo_path: Path,
    cases: list[EvalCase],
    index_if_missing: bool = True,
    *,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    margin_threshold: float = 0.0,
    min_lexical_overlap: int = 0,
) -> EvalMetrics:
    """Run retrieval evaluation on repo_path and compute hit@1, hit@3, MRR, and refusal rates."""
    if not cases:
        raise ValueError("Evaluation cases must not be empty.")

    if index_if_missing:
        index_repository(repo_path)

    _, chunks = load_index(repo_path)
    retriever = HybridRetriever(chunks)
    answerer = ExtractiveAnswerProvider(
        score_threshold=score_threshold,
        margin_threshold=margin_threshold,
        min_lexical_overlap=min_lexical_overlap,
    )

    hit1_vals: list[float] = []
    hit3_vals: list[float] = []
    rr_vals: list[float] = []
    refusal_vals: list[float] = []
    false_refusal_vals: list[float] = []
    case_results: list[EvalCaseResult] = []

    for case in cases:
        results = retriever.retrieve(case.question, top_k=3)
        ans = answerer.answer(case.question, results)
        refused = not ans.found
        top_3_labels = [f"{r.chunk.file_path}::{r.chunk.qualified_name}" for r in results]

        if case.is_unanswerable:
            refusal_vals.append(1.0 if refused else 0.0)
            case_results.append(
                EvalCaseResult(
                    question=case.question,
                    expected="UNANSWERABLE",
                    is_unanswerable=True,
                    refused=refused,
                    top_3=top_3_labels,
                )
            )
            continue

        rank_found = 0
        for rank, res in enumerate(results, start=1):
            c = res.chunk
            if (
                rank_found == 0
                and c.file_path == case.expected_file
                and (c.qualified_name == case.expected_symbol or c.symbol == case.expected_symbol)
            ):
                rank_found = rank

        rr = 1.0 / rank_found if rank_found > 0 else 0.0
        hit1 = rank_found == 1
        hit3 = 1 <= rank_found <= 3
        hit1_vals.append(1.0 if hit1 else 0.0)
        hit3_vals.append(1.0 if hit3 else 0.0)
        rr_vals.append(rr)
        false_refusal_vals.append(1.0 if refused else 0.0)

        case_results.append(
            EvalCaseResult(
                question=case.question,
                expected=f"{case.expected_file}::{case.expected_symbol}",
                is_unanswerable=False,
                refused=refused,
                top_3=top_3_labels,
                reciprocal_rank=round(rr, 4),
                hit_1=hit1,
                hit_3=hit3,
            )
        )

    n_ans = len(hit1_vals)
    n_unans = len(refusal_vals)
    return EvalMetrics(
        label=EVAL_BENCHMARK_LABEL,
        total_questions=len(cases),
        answerable_questions=n_ans,
        unanswerable_questions=n_unans,
        hit_at_1=round(sum(hit1_vals) / n_ans, 4) if n_ans else 0.0,
        hit_at_3=round(sum(hit3_vals) / n_ans, 4) if n_ans else 0.0,
        mrr=round(sum(rr_vals) / n_ans, 4) if n_ans else 0.0,
        hit_at_1_ci=_bootstrap_ci(hit1_vals),
        hit_at_3_ci=_bootstrap_ci(hit3_vals),
        mrr_ci=_bootstrap_ci(rr_vals),
        refusal_rate=round(sum(refusal_vals) / n_unans, 4) if n_unans else None,
        refusal_rate_ci=wilson_ci(int(sum(refusal_vals)), n_unans),
        false_refusal_rate=round(sum(false_refusal_vals) / n_ans, 4) if n_ans else None,
        false_refusal_rate_ci=wilson_ci(int(sum(false_refusal_vals)), n_ans),
        cases=case_results,
    )
