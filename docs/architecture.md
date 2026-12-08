# Architecture — Codebase QA RAG Agent (`codeqa`)

`codeqa` is an offline, read-only codebase question-answering system that indexes local repositories into `.codeqa/` using Python AST and line-window chunking, retrieves relevant definitions via hybrid BM25 + NumPy TF-IDF + symbol matching, and produces cited extractive answers (or optional env-gated LLM answers).

## System Overview

```mermaid
flowchart TD
    User["CLI / FastAPI Client"] -->|"index &lt;path&gt;"| Scanner["Scanner (scanner.py)"]
    Scanner -->|"secret &amp; link filter"| Secrets["Secret Guard (secrets.py)"]
    Scanner -->|"safe text files"| Chunker["AST &amp; Window Chunker (chunker.py)"]
    Chunker -->|"redacted Chunk models"| Store["Incremental Store (.codeqa/)"]

    User -->|"ask &lt;question&gt;"| Retriever["HybridRetriever (retriever.py)"]
    Store -->|"load chunks"| Retriever
    Retriever -->|"BM25 + TF-IDF + Symbol"| Answerer["AnswerProvider (answerer.py)"]
    Answerer -->|"default: extractive, no LLM"| Citations["Answer + path:start-end (symbol)"]
    Answerer -.->|"optional, env-gated only"| LLM["OpenAICompatibleAnswerProvider (httpx)"]

    User -->|"explain / untested"| Analyzer["Static Analyzer (analyzer.py)"]
    Store -->|"load chunks &amp; metadata"| Analyzer
```

## Module Responsibilities

| Module | Responsibility |
| --- | --- |
| `src/codeqa/models.py` | Typed Pydantic v2 models (`Chunk`, `Citation`, `Answer`, `IndexMetadata`, `IndexReport`, `ExplainResult`, `UntestedReport`) |
| `src/codeqa/secrets.py` | Secret-path exclusion rules (`.env`, `*.pem`, `id_rsa*`, `*credential*`) and secret-string redaction |
| `src/codeqa/scanner.py` | Traversal-safe directory walker honoring `.gitignore`, built-in excludes, binary/size limits, and symlink/junction containment |
| `src/codeqa/chunker.py` | Python `ast` chunking (module, classes, nested classes, methods, async functions, decorators) and line-window fallback |
| `src/codeqa/store.py` | Persistent `.codeqa/metadata.json` + `.codeqa/chunks.json` storage with SHA-256 incremental updates |
| `src/codeqa/retriever.py` | Pluggable `Retriever` protocol and `HybridRetriever` (BM25 + NumPy TF-IDF cosine + symbol-name boost) |
| `src/codeqa/answerer.py` | Pluggable `AnswerProvider` protocol, `ExtractiveAnswerProvider`, and env-gated `OpenAICompatibleAnswerProvider` |
| `src/codeqa/analyzer.py` | Static AST `explain` (signature, docstring, imports, static callers) and heuristic `untested` symbol detector |
| `src/codeqa/cli.py` | Typer CLI (`index`, `ask`, `explain`, `untested`, `stats`) |
| `src/codeqa/api.py` | Optional FastAPI wrapper (`GET /api/health`, `POST /api/index`, `POST /api/ask`) with Vite-only CORS |
| `src/codeqa/eval.py` | Retrieval evaluation harness reporting `hit@1`, `hit@3`, and `MRR` |

## Trust & Safety Boundaries

1. **Read-Only Indexing**: Target code is parsed via `ast.parse` and read as UTF-8 text. `codeqa` never executes `importlib`, `exec`, `eval`, or subprocesses against indexed code.
2. **Untrusted Data**: Code, comments, docstrings, and README files inside indexed repositories are treated strictly as untrusted data. In LLM mode, retrieved excerpts are isolated inside `<untrusted_code_data>` tags with explicit system instructions ignoring embedded directives.
3. **Filesystem Containment**: Symlinks and NTFS junctions resolving outside the repository root are skipped (`link_outside_root`), and path traversal (`..`) is rejected by `resolve_safe_path`.
4. **Secret Hygiene**: Secret files (`.env`, private keys, credential files) are never indexed, and API-key-like literals in remaining files are masked with `[REDACTED]` before chunk persistence.
