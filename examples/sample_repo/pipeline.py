"""Data ingestion and record transformation pipeline."""

from __future__ import annotations


def transform_row(row: dict[str, str]) -> dict[str, str]:
    """Normalize keys to lowercase and trim whitespace around string values."""
    return {k.strip().lower(): v.strip() for k, v in row.items()}


class DataPipeline:
    """Batch ingestion pipeline for structured dictionary records."""

    def __init__(self, source_name: str) -> None:
        self.source_name = source_name
        self.records: list[dict[str, str]] = []

    def ingest_records(self, rows: list[dict[str, str]]) -> int:
        """Transform and append incoming rows, returning count ingested."""
        cleaned = [transform_row(r) for r in rows]
        self.records.extend(cleaned)
        return len(cleaned)

    def export_summary(self) -> dict[str, object]:
        """Summarize pipeline source name and total ingested row count."""
        return {"source": self.source_name, "count": len(self.records)}
