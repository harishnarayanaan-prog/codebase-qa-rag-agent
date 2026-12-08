"""Persistent .codeqa/ index storage and incremental re-indexing."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import TypeAdapter

from codeqa.chunker import DEFAULT_OVERLAP_LINES, DEFAULT_WINDOW_LINES, chunk_file
from codeqa.models import Chunk, FileRecord, IndexMetadata, IndexReport
from codeqa.scanner import DEFAULT_MAX_FILE_BYTES, scan_repository

INDEX_DIR_NAME = ".codeqa"
METADATA_FILE = "metadata.json"
CHUNKS_FILE = "chunks.json"

_CHUNK_LIST_ADAPTER = TypeAdapter(list[Chunk])


def index_dir_for(root: Path) -> Path:
    """Return the .codeqa directory path for a repository root."""
    return root.resolve() / INDEX_DIR_NAME


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_index(root: Path) -> tuple[IndexMetadata, list[Chunk]]:
    """Load persisted IndexMetadata and Chunks from <root>/.codeqa/."""
    idx_dir = index_dir_for(root)
    meta_path = idx_dir / METADATA_FILE
    chunks_path = idx_dir / CHUNKS_FILE
    if not meta_path.is_file() or not chunks_path.is_file():
        raise FileNotFoundError(
            f"No index found at {idx_dir}. Run 'codeqa index <path>' first."
        )
    metadata = IndexMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
    chunks = _CHUNK_LIST_ADAPTER.validate_json(chunks_path.read_text(encoding="utf-8"))
    return metadata, chunks


def save_index(root: Path, metadata: IndexMetadata, chunks: list[Chunk]) -> None:
    """Persist IndexMetadata and Chunks under <root>/.codeqa/."""
    idx_dir = index_dir_for(root)
    idx_dir.mkdir(parents=True, exist_ok=True)
    meta_path = idx_dir / METADATA_FILE
    chunks_path = idx_dir / CHUNKS_FILE

    meta_tmp = idx_dir / f"{METADATA_FILE}.tmp"
    chunks_tmp = idx_dir / f"{CHUNKS_FILE}.tmp"

    meta_tmp.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
    chunks_json = json.dumps([c.model_dump(mode="json") for c in chunks], indent=2)
    chunks_tmp.write_text(chunks_json, encoding="utf-8")

    meta_tmp.replace(meta_path)
    chunks_tmp.replace(chunks_path)


def index_repository(
    root: Path,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    window_lines: int = DEFAULT_WINDOW_LINES,
    overlap_lines: int = DEFAULT_OVERLAP_LINES,
) -> IndexReport:
    """Scan root and incrementally update the persistent index in .codeqa/."""
    root_resolved = root.resolve(strict=True)
    scan = scan_repository(root_resolved, max_file_bytes=max_file_bytes)

    existing_meta: IndexMetadata | None = None
    existing_chunks_by_file: dict[str, list[Chunk]] = {}
    try:
        existing_meta, existing_chunks = load_index(root_resolved)
        for chunk in existing_chunks:
            existing_chunks_by_file.setdefault(chunk.file_path, []).append(chunk)
    except (FileNotFoundError, ValueError):
        existing_meta = None

    old_files = existing_meta.files if existing_meta is not None else {}
    scanned_rel_set = {p.as_posix() for p in scan.files}

    added = 0
    updated = 0
    deleted = 0
    unchanged = 0

    for old_path in old_files:
        if old_path not in scanned_rel_set:
            deleted += 1

    new_files: dict[str, FileRecord] = {}
    new_chunks: list[Chunk] = []

    for rel_path in scan.files:
        rel_posix = rel_path.as_posix()
        abs_path = root_resolved / rel_path
        raw_bytes = abs_path.read_bytes()
        digest = _sha256_bytes(raw_bytes)

        prev_record = old_files.get(rel_posix)
        if (
            prev_record is not None
            and prev_record.sha256 == digest
            and rel_posix in existing_chunks_by_file
        ):
            unchanged += 1
            new_files[rel_posix] = prev_record
            new_chunks.extend(existing_chunks_by_file[rel_posix])
            continue

        if prev_record is None:
            added += 1
        else:
            updated += 1

        text = raw_bytes.decode("utf-8", errors="replace")
        file_chunks = chunk_file(
            rel_path,
            text,
            window_lines=window_lines,
            overlap_lines=overlap_lines,
        )
        new_chunks.extend(file_chunks)
        new_files[rel_posix] = FileRecord(
            file_path=rel_posix,
            sha256=digest,
            size_bytes=len(raw_bytes),
            line_count=len(text.splitlines()),
            chunk_ids=[c.chunk_id for c in file_chunks],
        )

    now = datetime.now(UTC)
    created_at = existing_meta.created_at if existing_meta is not None else now
    metadata = IndexMetadata(
        root_path=str(root_resolved),
        created_at=created_at,
        updated_at=now,
        file_count=len(new_files),
        chunk_count=len(new_chunks),
        files=new_files,
    )
    save_index(root_resolved, metadata, new_chunks)

    return IndexReport(
        root_path=str(root_resolved),
        added=added,
        updated=updated,
        deleted=deleted,
        unchanged=unchanged,
        skipped=len(scan.skipped),
        total_files=len(new_files),
        total_chunks=len(new_chunks),
        skipped_reasons=scan.skipped,
    )
