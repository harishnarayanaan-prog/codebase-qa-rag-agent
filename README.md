# Codebase QA RAG Agent (`codeqa`)

An offline, read-only codebase question-answering tool that indexes local repositories using Python AST + line-window chunking, retrieves relevant definitions with hybrid BM25 + NumPy TF-IDF + symbol matching, and returns extractive answers with exact `path:start-end (symbol)` citations.

> **Read-Only & Untrusted Data Policy**: `codeqa` never imports, compiles for execution, or runs any code from the repositories it indexes. Indexed source files, comments, docstrings, and READMEs are treated strictly as untrusted data.

## Features
- **Traversal-Safe Scanner**: Respects `.gitignore`, built-in excludes (`.git`, `node_modules`, `.venv`, `__pycache__`, `dist`, `build`, `.codeqa`), binary detection, file size limits, and refuses symlinks/junctions or paths escaping the repository root.
- **Secret Protection**: Skips `.env`, private keys (`*.pem`, `id_rsa*`), and credential-pattern files; masks API-key-like strings with `[REDACTED]` in persisted chunks.
- **Python AST & Fallback Chunking**: Extracts exact line ranges (including decorators) for modules, functions, async functions, classes, nested classes, and methods; falls back cleanly to overlapping line windows for non-Python or syntax-error files.
- **Incremental `.codeqa/` Index**: Tracks SHA-256 file hashes so re-indexing only processes added, modified, or deleted files.
- **Hybrid Retrieval & Extractive Citations**: Combines pure-Python BM25, NumPy TF-IDF cosine similarity, and symbol-definition boosting. Defaults to `extractive, no LLM` with `"No relevant code found"` below the relevance threshold.
- **Static Analysis Commands**: `explain` (signature, docstring, imports, static callers) and `untested` (heuristic detection of public symbols unreferenced by tests, with suggested test ideas).
- **Optional Env-Gated LLM & FastAPI Wrapper**: Optional `OpenAICompatibleAnswerProvider` via `httpx` (only active when `CODEQA_LLM_API_KEY` is set) and optional FastAPI endpoints (`GET /api/health`, `POST /api/index`, `POST /api/ask`) with CORS restricted to local Vite origins.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Copy `.env.example` to `.env` only if you want to enable an optional OpenAI-compatible LLM endpoint (`CODEQA_LLM_API_KEY`). Without a key, `codeqa` runs 100% offline in `extractive, no LLM` mode.

## CLI Usage

```powershell
# 1. Index (or incrementally re-index) a repository
.\.venv\Scripts\codeqa.exe index D:\path\to\repo

# 2. Ask a question
.\.venv\Scripts\codeqa.exe ask "where is parse_config defined" --path D:\path\to\repo

# 3. Explain a file or symbol (static AST only)
.\.venv\Scripts\codeqa.exe explain parse_config --path D:\path\to\repo

# 4. List public symbols without test references (heuristic suggestions)
.\.venv\Scripts\codeqa.exe untested --path D:\path\to\repo

# 5. Inspect index statistics
.\.venv\Scripts\codeqa.exe stats --path D:\path\to\repo
```

Optional FastAPI server (requires running outside a network-restricted sandbox):

```powershell
.\.venv\Scripts\python.exe -m uvicorn codeqa.api:app --host 127.0.0.1 --port 8000
```

## Verification & Evaluation

- **Lint**: `.\.venv\Scripts\python.exe -m ruff check .` -> `All checks passed!` (`examples/` excluded in `pyproject.toml`).
- **Tests & Coverage**: `.\.venv\Scripts\python.exe -m pytest -q --cov=codeqa --cov-report=term-missing` -> **85 passed** outside the sandbox (real OS symlink/`mklink /J` test passes outside the sandbox; skipped inside sandbox due to `Access is denied`), **94% total coverage**.
- **Synthetic Retrieval Evaluation** (`extractive retriever, small synthetic sample repo; not a general benchmark`):
  - Easy smoke set (`examples/sample_repo/`, 16 queries): `hit@1 = 1.0000`, `hit@3 = 1.0000`, `MRR = 1.0000`.
  - Locked `hard_final` (`examples/sample_repo_v2/`, 20 paraphrased + 10 unanswerable queries, `thr=0.38`, evaluated ONCE): `hit@1 = 0.45` (`[0.2500, 0.6500]`), `hit@3 = 0.8500` (`[0.7000, 1.0000]`), `MRR = 0.62` (`0.6167 [0.4417, 0.7833]`), correct refusal `7/10` (`0.7000`, Wilson 95% CI `[0.3968, 0.8922]`), false refusal `0/20` (`0.0000`, Wilson 95% CI `[0.0000, 0.1611]`). Note that the lexical BM25/TF-IDF retriever is weak on paraphrases (`hit@1 = 0.45` when queries avoid exact symbol names). See [docs/evaluation.md](docs/evaluation.md).

## Documentation
- [Architecture](docs/architecture.md)
- [Design Decisions](docs/design_decisions.md)
- [Evaluation](docs/evaluation.md)
- [Verification Matrix](docs/verification_matrix.md)

## Pending Roadmap (COULD Tier)
- Tree-sitter multi-language AST chunking
- Live end-to-end LLM run with a real API key
- Optional `sentence-transformers` dense embeddings
- Web UI and Docker packaging
