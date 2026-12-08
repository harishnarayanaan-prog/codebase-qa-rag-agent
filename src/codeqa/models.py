"""Typed Pydantic v2 data models for codeqa."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ChunkKind = Literal[
    "module",
    "class",
    "function",
    "async_function",
    "method",
    "async_method",
    "text",
]


class Chunk(BaseModel):
    """A single indexed code or text chunk from a repository file."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    file_path: str
    symbol: str
    qualified_name: str
    kind: ChunkKind
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    content: str
    signature: str = ""
    docstring: str = ""
    imports: list[str] = Field(default_factory=list)
    is_fallback: bool = False


class FileRecord(BaseModel):
    """Tracked metadata for a single indexed file."""

    model_config = ConfigDict(frozen=True)

    file_path: str
    sha256: str
    size_bytes: int = Field(ge=0)
    line_count: int = Field(ge=0)
    chunk_ids: list[str] = Field(default_factory=list)


class IndexMetadata(BaseModel):
    """Persistent metadata stored in .codeqa/metadata.json."""

    version: str = "0.1.0"
    root_path: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    file_count: int = Field(default=0, ge=0)
    chunk_count: int = Field(default=0, ge=0)
    files: dict[str, FileRecord] = Field(default_factory=dict)


class IndexReport(BaseModel):
    """Summary returned by incremental indexing."""

    root_path: str
    added: int = Field(default=0, ge=0)
    updated: int = Field(default=0, ge=0)
    deleted: int = Field(default=0, ge=0)
    unchanged: int = Field(default=0, ge=0)
    skipped: int = Field(default=0, ge=0)
    total_files: int = Field(default=0, ge=0)
    total_chunks: int = Field(default=0, ge=0)
    skipped_reasons: dict[str, str] = Field(default_factory=dict)


class Citation(BaseModel):
    """Source location and score backing an answer."""

    model_config = ConfigDict(frozen=True)

    file_path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    symbol: str
    score: float = Field(ge=0.0)
    snippet: str = ""

    def format_compact(self) -> str:
        """Format citation as 'path:start-end (symbol)'."""
        return f"{self.file_path}:{self.start_line}-{self.end_line} ({self.symbol})"


class RetrievalResult(BaseModel):
    """A retrieved chunk paired with its relevance score breakdown."""

    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float = Field(ge=0.0)
    bm25_score: float = Field(default=0.0, ge=0.0)
    tfidf_score: float = Field(default=0.0, ge=0.0)
    symbol_score: float = Field(default=0.0, ge=0.0)


class Answer(BaseModel):
    """Structured QA answer returned by an AnswerProvider."""

    question: str
    answer_text: str
    provider_label: str
    found: bool
    citations: list[Citation] = Field(default_factory=list)


class ExplainResult(BaseModel):
    """Static explanation for a file path or symbol."""

    target: str
    found: bool
    file_path: str = ""
    symbol: str = ""
    kind: str = ""
    start_line: int = 0
    end_line: int = 0
    signature: str = ""
    docstring: str = ""
    imports: list[str] = Field(default_factory=list)
    callers: list[str] = Field(default_factory=list)
    note: str = "static analysis only; target code is never imported or executed"


class UntestedSymbol(BaseModel):
    """A public symbol without a detected test reference."""

    file_path: str
    symbol: str
    kind: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    suggested_tests: list[str] = Field(default_factory=list)


class UntestedReport(BaseModel):
    """Heuristic report of public symbols lacking test references."""

    label: str = "heuristic static analysis; suggestions only"
    total_public_symbols: int = Field(default=0, ge=0)
    tested_symbols: int = Field(default=0, ge=0)
    untested_symbols: list[UntestedSymbol] = Field(default_factory=list)
