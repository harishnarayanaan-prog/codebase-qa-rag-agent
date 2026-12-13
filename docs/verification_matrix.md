# Verification Matrix

## Legend
- **Implemented**: Code exists in `src/codeqa/`
- **Unit-test verified**: Verified by `pytest` unit tests
- **Integration-test verified**: Verified across multiple modules or CLI/API workflows
- **Mock-verified**: Verified using `httpx.MockTransport` (not a live network API call)
- **Lint verified**: Verified by `ruff check src tests`
- **Not verified**: Not verified in this environment (e.g. skipped by sandbox permissions)

## Matrix

| Feature / Requirement | Status | Evidence |
| --- | --- | --- |
| Safe project layout, `.gitignore`, `.env.example`, `pyproject.toml` | Implemented, Lint verified | `pyproject.toml`, `.gitignore`, `.env.example` |
| Directory scanner (`.gitignore`, built-in excludes, binaries, size limit) | Unit-test verified, Lint verified | `tests/test_scanner_and_safety.py` |
| Traversal refusal (`resolve_safe_path`) | Unit-test verified, Lint verified | `test_scanner_refuses_path_traversal` |
| Symlink / junction escape guard (unit-mocked link check) | Unit-test verified, Lint verified | `test_scanner_link_guard_blocks_external_target_unit` |
| OS symlink / `mklink /J` escape test | Integration-test verified (outside sandbox); skipped in sandbox (`Access is denied`) | `test_scanner_does_not_follow_links_outside_root` |
| Secret file exclusion & chunk secret redaction | Unit-test verified, Lint verified | `tests/test_scanner_and_safety.py` |
| Read-only guarantee (never imports/executes indexed code) | Integration-test verified, Lint verified | `test_tool_never_imports_or_executes_indexed_code` |
| Prompt-injection resistance (treated as untrusted data) | Unit-test verified, Mock-verified, Lint verified | `test_prompt_injection_and_secret_redaction_in_stored_chunks`, `test_llm_provider_wraps_chunks_as_untrusted_data_mocked` |
| Python AST chunker (module, classes, nested classes, async, decorators) & fallback | Unit-test verified, Lint verified | `tests/test_chunker_and_store.py` |
| Persistent `.codeqa/` store & SHA-256 incremental re-index | Unit-test verified, Integration-test verified, Lint verified | `tests/test_chunker_and_store.py` |
| Hybrid retrieval (BM25 + TF-IDF + symbol ranking) | Unit-test verified, Lint verified | `tests/test_retrieval_and_answers.py` |
| Extractive answerer (`"extractive, no LLM"`), citations, below-threshold check | Unit-test verified, Lint verified | `tests/test_retrieval_and_answers.py` |
| Env-gated `OpenAICompatibleAnswerProvider` (`httpx`) | Mock-verified, Lint verified | `test_create_answer_provider_env_gating`, `test_llm_provider_wraps_chunks_as_untrusted_data_mocked` |
| Static `explain` & heuristic `untested` | Unit-test verified, Lint verified | `tests/test_analyzer_and_cli.py` |
| CLI (`index`, `ask`, `explain`, `untested`, `stats`) & exit codes | Integration-test verified, Lint verified | `tests/test_analyzer_and_cli.py` |
| Optional FastAPI wrapper (`/api/health`, `/api/index`, `/api/ask`, Vite CORS) | Integration-test verified (in-process ASGI), Lint verified | `tests/test_api.py` |
| Retrieval evaluation harness (16 easy smoke + 28 hard w/ CIs & refusal) | Integration-test verified, Lint verified | `tests/test_evaluation.py`, `docs/evaluation.md` |
| Tree-sitter multi-language chunking, live LLM run, sentence-transformers, web UI, Docker | Pending | Listed in roadmap |
