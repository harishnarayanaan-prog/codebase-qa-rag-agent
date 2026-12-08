"""Retrieval evaluation harness (hit@1, hit@3, MRR) for codeqa."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from codeqa.retriever import HybridRetriever
from codeqa.store import index_repository, load_index

EVAL_BENCHMARK_LABEL = "extractive retriever, small synthetic sample repo; not a general benchmark"


class EvalCase(BaseModel):
    """Single hand-written evaluation question and expected source target."""

    question: str
    expected_file: str
    expected_symbol: str


class EvalCaseResult(BaseModel):
    """Per-question evaluation outcome."""

    question: str
    expected: str
    top_3: list[str] = Field(default_factory=list)
    reciprocal_rank: float = 0.0
    hit_1: bool = False
    hit_3: bool = False


class EvalMetrics(BaseModel):
    """Aggregated retrieval metrics across evaluation cases."""

    label: str = EVAL_BENCHMARK_LABEL
    total_questions: int
    hit_at_1: float
    hit_at_3: float
    mrr: float
    cases: list[EvalCaseResult] = Field(default_factory=list)


def load_eval_cases(questions_path: Path) -> list[EvalCase]:
    """Load evaluation questions from JSON file."""
    raw = json.loads(questions_path.read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in raw]


def evaluate_retrieval(
    repo_path: Path,
    cases: list[EvalCase],
    index_if_missing: bool = True,
) -> EvalMetrics:
    """Run retrieval evaluation on repo_path and compute hit@1, hit@3, and MRR."""
    if not cases:
        raise ValueError("Evaluation cases must not be empty.")

    if index_if_missing:
        index_repository(repo_path)

    _, chunks = load_index(repo_path)
    retriever = HybridRetriever(chunks)

    hit_1_count = 0
    hit_3_count = 0
    rr_sum = 0.0
    case_results: list[EvalCaseResult] = []

    for case in cases:
        results = retriever.retrieve(case.question, top_k=3)
        rank_found = 0
        top_3_labels: list[str] = []

        for rank, res in enumerate(results, start=1):
            c = res.chunk
            label = f"{c.file_path}::{c.qualified_name}"
            top_3_labels.append(label)
            if rank_found == 0 and c.file_path == case.expected_file and (
                c.qualified_name == case.expected_symbol or c.symbol == case.expected_symbol
            ):
                rank_found = rank

        rr = 1.0 / rank_found if rank_found > 0 else 0.0
        hit1 = rank_found == 1
        hit3 = 1 <= rank_found <= 3
        if hit1:
            hit_1_count += 1
        if hit3:
            hit_3_count += 1
        rr_sum += rr

        case_results.append(
            EvalCaseResult(
                question=case.question,
                expected=f"{case.expected_file}::{case.expected_symbol}",
                top_3=top_3_labels,
                reciprocal_rank=round(rr, 4),
                hit_1=hit1,
                hit_3=hit3,
            )
        )

    total = len(cases)
    return EvalMetrics(
        label=EVAL_BENCHMARK_LABEL,
        total_questions=total,
        hit_at_1=round(hit_1_count / total, 4),
        hit_at_3=round(hit_3_count / total, 4),
        mrr=round(rr_sum / total, 4),
        cases=case_results,
    )
