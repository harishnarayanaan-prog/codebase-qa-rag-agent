# Retrieval Evaluation

> **Label**: `extractive retriever, small synthetic sample repo; not a general benchmark`

## 1. Easy Smoke Set (`examples/sample_repo/`, 16 Queries)
- **Repository**: [`examples/sample_repo/`](../examples/sample_repo/) (`5,169` bytes across 5 Python modules and 1 README, under 20 KB)
- **Questions**: [`examples/eval_questions.json`](../examples/eval_questions.json) (16 hand-written symbol and natural-language queries; treats as a smoke test)
- **Retriever**: `HybridRetriever` (pure-Python BM25 + NumPy TF-IDF cosine similarity + AST symbol-name matching)
- **Answer / LLM mode**: Extractive retrieval only (no LLM used)

| Metric | Value | 95% Bootstrap CI (1000 resamples, seed=42) |
| --- | ---: | --- |
| Answerable questions | `16` | — |
| `hit@1` | `1.0000` (`16/16`) | `[1.0000, 1.0000]` |
| `hit@3` | `1.0000` (`16/16`) | `[1.0000, 1.0000]` |
| `MRR` | `1.0000` | `[1.0000, 1.0000]` |

## 2. Hard DEV Set (`examples/sample_repo_v2/`, 28 Queries, v1 History)
- **Repository**: [`examples/sample_repo_v2/`](../examples/sample_repo_v2/) (synthetic multi-module service under 60 KB: `auth_vault.py`, `webhooks.py`, `throttling.py`, `billing.py`, `resilience.py`, `lru_cache.py`, `audit_chain.py`, `gateway.py`, `README.md`)
- **Questions (DEV)**: [`examples/eval_questions_hard.json`](../examples/eval_questions_hard.json) (`21` paraphrased/behavioural/cross-file questions avoiding exact symbol names + `7` unanswerable out-of-scope questions)
- **v1 Protocol (History)**: Refusal used `ExtractiveAnswerProvider(score_threshold=0.14)` only.

| Metric (v1 History) | Value | 95% Bootstrap CI (1000 resamples, seed=42) | Notes |
| --- | ---: | --- | --- |
| Answerable questions | `21` | — | Paraphrases & cross-file queries |
| `hit@1` | `0.5238` | `[0.3333, 0.7143]` | Top-1 exact target |
| `hit@3` | `0.8571` | `[0.7143, 1.0000]` | Within top 3 |
| `MRR` | `0.6825` | `[0.5238, 0.8333]` | Mean Reciprocal Rank |
| Unanswerable questions | `7` | — | Out-of-scope queries |
| Correct refusal rate | `0.4286` (`3/7`) | `[0.1582, 0.7495]` (Wilson 95% CI) | 4/7 out-of-scope queries exceeded `score_threshold=0.14` |

## 3. Refusal Calibration Protocol (v2 — Pre-Registered Before `hard_final` Run)
- **DEV Set**: `examples/eval_questions_hard.json` (28 queries: 21 answerable, 7 unanswerable).
- **Locked `hard_final` Set**: [`examples/eval_questions_hard_final.json`](../examples/eval_questions_hard_final.json) (`30` NEW queries: `20` answerable, `10` unanswerable).
  - **SHA-256**: `B21FEF21D33CB40421519C97D7827E2F480AFA42E8CCCCDB8EAD230D8A2C3A41`
- **Candidate Refusal Rules** (evaluated on DEV only):
  1. `score_threshold`: refuse if `top1.score < score_threshold` (`{0.14, 0.18, 0.22, 0.26, 0.30}`).
  2. `top1_top2_margin`: refuse if `(top1.score - top2.score) < margin` (`{0.02, 0.04, 0.06}`).
  3. `min_lexical_overlap`: refuse if `query_chunk_lexical_overlap(question, top1.chunk) < min_overlap` (`{1, 2, 3}` distinct non-stopword query tokens).
  4. `combined`: refuse if `top1.score < score_threshold` OR `lexical_overlap < min_overlap` OR (`margin_threshold > 0` and `(top1.score - top2.score) < margin_threshold`).
- **Selection Criterion on DEV**: Maximize `(correct_answers + correct_refusals)` subject to `false_refusal_rate <= 0.10` (`<= 2/21` answerable queries refused).
- **Locking Rule**: Freeze the winning v2 rule and thresholds on DEV, then evaluate `hard_final` **once** without any further tuning.
- **DEV Calibration Outcome**: Winning rule on DEV is `score_threshold = 0.38` (`margin_threshold = 0.0`, `min_lexical_overlap = 0`), achieving `25/28` (`20/21` answerable, `5/7` unanswerable, `false_refusal_rate = 0.0476 <= 0.10`). Lexical-overlap rules (`min_lexical_overlap >= 1`) were rejected on DEV because paraphrased answerable queries had `false_refusal_rate = 0.2381`.

## 4. DEV (v2) vs Locked `hard_final` (v2) Results

> **Label**: `extractive retriever, small synthetic sample repo; not a general benchmark` (synthetic; no LLM used).

| Split | `hit@1` (95% Boot CI) | `hit@3` (95% Boot CI) | `MRR` (95% Boot CI) | Correct Refusal (Wilson 95% CI) | False Refusal (Wilson 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DEV v1 (history, `thr=0.14`, 28q) | `0.5238` `[0.3333, 0.7143]` | `0.8571` `[0.7143, 1.0000]` | `0.6825` `[0.5238, 0.8333]` | `0.4286` (`3/7`) `[0.1582, 0.7495]` | `0.0000` (`0/21`) `[0.0000, 0.1546]` |
| DEV v2 (`thr=0.38`, 28q) | `0.5238` `[0.3333, 0.7143]` | `0.8571` `[0.7143, 1.0000]` | `0.6825` `[0.5238, 0.8333]` | `0.7143` (`5/7`) `[0.3589, 0.9178]` | `0.0476` (`1/21`) `[0.0085, 0.2267]` |
| `hard_final` v2 (`thr=0.38`, 30q, evaluated ONCE) | `0.4500` `[0.2500, 0.6500]` | `0.8500` `[0.7000, 1.0000]` | `0.6167` `[0.4417, 0.7833]` | `0.7000` (`7/10`) `[0.3968, 0.8922]` | `0.0000` (`0/20`) `[0.0000, 0.1611]` |

## Limitations

- Lexical BM25/TF-IDF struggles when queries avoid symbol names (`hit@1` drops from `1.0000` on the easy smoke set to `0.5238` on the hard set), and lexical overlap on generic terms causes `4/7` unanswerable queries to score above `0.14`.
