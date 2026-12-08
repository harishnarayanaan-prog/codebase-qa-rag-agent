# Design Decisions

## 1. Zero-Framework RAG Pipeline (No LangChain / LlamaIndex)
- **Decision**: Implement scanning, AST chunking, BM25, TF-IDF, and extractive answering directly with Python stdlib (`ast`, `os`, `pathlib`, `hashlib`), Pydantic v2, and NumPy.
- **Rationale**: Keeps retrieval ranking transparent, deterministic, offline-capable with zero model downloads, and free of hidden prompt templates or transitive bloat.

## 2. Pure-Python BM25 + NumPy TF-IDF + Symbol Matching
- **Decision**: Combine normalized BM25, NumPy L2-normalized TF-IDF cosine similarity, and exact/qualified symbol-name boosting in `HybridRetriever`.
- **Rationale**: Pure lexical TF-IDF/BM25 alone can rank a file that *mentions* a function ten times above its one-line definition. Adding an explicit symbol-definition boost ensures queries like `"where is parse_config defined"` rank the AST definition chunk first.

## 3. Extractive Default + Strictly Env-Gated Optional LLM
- **Decision**: Default to `ExtractiveAnswerProvider` (`"extractive, no LLM"`) and only instantiate `OpenAICompatibleAnswerProvider` when `CODEQA_LLM_API_KEY` is provided in the environment or `.env`.
- **Rationale**: Guarantees full offline usability without paid API keys while preserving a clean `AnswerProvider` protocol for optional synthesis.

## 4. Python AST Chunking with Safe Fallback
- **Decision**: Use `ast.parse` to extract exact line ranges (including leading `@decorator` lines) for modules, classes, nested classes, functions, async functions, and methods, falling back to configurable overlapping line windows for non-Python files or unparseable Python files.
- **Rationale**: Exact symbol boundaries improve citation precision (`path:start-end (symbol)`), while fallback windowing prevents crashes on syntax errors or partial files.

## 5. Static-Only `explain` and Heuristic `untested`
- **Decision**: Implement `explain` and `untested` exclusively via `ast.parse` and static identifier matching across indexed `.py` files.
- **Rationale**: Importing arbitrary user code to inspect `__doc__` or `inspect.signature` would execute top-level side effects. Static analysis guarantees read-only safety while acknowledging that dynamic calls (`getattr`, reflection) are out of scope (hence `untested` is explicitly labelled as a heuristic).

## 6. Persistent SHA-256 Incremental Index in `.codeqa/`
- **Decision**: Store `IndexMetadata` (including per-file SHA-256 digests) and `Chunk` lists as JSON in `<root>/.codeqa/`.
- **Rationale**: Re-indexing skips unchanged files, updates modified files, and prunes deleted files quickly without requiring an external vector database.
