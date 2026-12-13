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

## 2. Hard Evaluation Set (`examples/sample_repo_v2/`, 28 Queries)
- **Repository**: [`examples/sample_repo_v2/`](../examples/sample_repo_v2/) (synthetic multi-module service under 60 KB: `auth_vault.py`, `webhooks.py`, `throttling.py`, `billing.py`, `resilience.py`, `lru_cache.py`, `audit_chain.py`, `gateway.py`, `README.md`)
- **Questions**: [`examples/eval_questions_hard.json`](../examples/eval_questions_hard.json) (`21` paraphrased/behavioural/cross-file questions avoiding exact symbol names + `7` unanswerable out-of-scope questions)
- **Protocol**: The retriever was NOT tuned on these questions after measuring results. Refusal is evaluated using `ExtractiveAnswerProvider(score_threshold=0.14)`.

| Metric | Value | 95% Bootstrap CI (1000 resamples, seed=42) | Notes |
| --- | ---: | --- | --- |
| Answerable questions | `21` | — | Paraphrases & cross-file queries |
| `hit@1` | `0.5238` | `[0.3333, 0.7143]` | Top-1 exact target |
| `hit@3` | `0.8571` | `[0.7143, 1.0000]` | Within top 3 |
| `MRR` | `0.6825` | `[0.5238, 0.8333]` | Mean Reciprocal Rank |
| Unanswerable questions | `7` | — | Out-of-scope queries |
| Correct refusal rate | `0.4286` (`3/7`) | `[0.1429, 0.8571]` | 4/7 out-of-scope queries exceeded `score_threshold=0.14` |

## Limitations

- Lexical BM25/TF-IDF struggles when queries avoid symbol names (`hit@1` drops from `1.0000` on the easy smoke set to `0.5238` on the hard set), and lexical overlap on generic terms causes `4/7` unanswerable queries to score above `0.14`.
