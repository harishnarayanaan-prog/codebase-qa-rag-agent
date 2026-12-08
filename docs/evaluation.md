# Retrieval Evaluation

> **Label**: `extractive retriever, small synthetic sample repo; not a general benchmark`

## Dataset
- **Repository**: [`examples/sample_repo/`](../examples/sample_repo/) (5,169 bytes across 5 Python modules and 1 README, under the 20 KB cap)
- **Questions**: [`examples/eval_questions.json`](../examples/eval_questions.json) (16 hand-written symbol and natural-language queries)
- **Retriever**: `HybridRetriever` (pure-Python BM25 + NumPy TF-IDF cosine similarity + AST symbol-name matching)
- **Answer / LLM mode**: Extractive retrieval only (no LLM used)

## Measured Results (Real Run)

| Metric | Value | Notes |
| --- | --- | --- |
| Total questions | 16 | Hand-written synthetic queries |
| `hit@1` | 1.0000 (16/16) | Expected symbol ranked #1 |
| `hit@3` | 1.0000 (16/16) | Expected symbol within top 3 |
| `MRR` | 1.0000 | Mean Reciprocal Rank across top 3 |

## Reproduce Locally

```powershell
.\.venv\Scripts\python.exe -c "import shutil, tempfile; from pathlib import Path; from codeqa.eval import evaluate_retrieval, load_eval_cases; tmp = Path(tempfile.mkdtemp()); dst = tmp / 'sample_repo'; shutil.copytree('examples/sample_repo', dst); m = evaluate_retrieval(dst, load_eval_cases(Path('examples/eval_questions.json'))); print(m.model_dump_json(indent=2)); shutil.rmtree(tmp)"
```
