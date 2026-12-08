"""Typer CLI for codeqa: index, ask, explain, untested, and stats."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import typer

from codeqa.analyzer import explain_target, find_untested_symbols
from codeqa.answerer import DEFAULT_SCORE_THRESHOLD, create_answer_provider
from codeqa.chunker import DEFAULT_OVERLAP_LINES, DEFAULT_WINDOW_LINES
from codeqa.retriever import HybridRetriever
from codeqa.scanner import DEFAULT_MAX_FILE_BYTES
from codeqa.store import index_repository, load_index

app = typer.Typer(
    name="codeqa",
    help="Offline, read-only codebase QA RAG agent with precise citations.",
    no_args_is_help=True,
)


def _resolve_repo_root(path: Path) -> Path:
    if not path.exists() or not path.is_dir():
        typer.echo(f"Error: repository directory not found: {path}", err=True)
        raise typer.Exit(code=1)
    return path.resolve()


@app.command()
def index(
    path: Path = typer.Argument(..., help="Path to local repository to index."),
    max_bytes: int = typer.Option(DEFAULT_MAX_FILE_BYTES, help="Max file size in bytes."),
    window_lines: int = typer.Option(DEFAULT_WINDOW_LINES, help="Fallback chunk window lines."),
    overlap_lines: int = typer.Option(DEFAULT_OVERLAP_LINES, help="Fallback chunk overlap lines."),
) -> None:
    """Index a local codebase into <path>/.codeqa/ (incremental by SHA-256 hash)."""
    root = _resolve_repo_root(path)
    try:
        report = index_repository(
            root,
            max_file_bytes=max_bytes,
            window_lines=window_lines,
            overlap_lines=overlap_lines,
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    typer.echo(f"Indexed repository: {report.root_path}")
    typer.echo(
        f"added={report.added} updated={report.updated} deleted={report.deleted} "
        f"unchanged={report.unchanged} skipped={report.skipped}"
    )
    typer.echo(f"total_files={report.total_files} total_chunks={report.total_chunks}")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Natural-language question about the codebase."),
    path: Path = typer.Option(Path("."), "--path", "-p", help="Indexed repository root."),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of top chunks to retrieve."),
    threshold: float = typer.Option(
        DEFAULT_SCORE_THRESHOLD, "--threshold", help="Minimum score threshold."
    ),
) -> None:
    """Answer a question about the indexed codebase with citations."""
    if not question.strip():
        typer.echo("Error: question must not be empty.", err=True)
        raise typer.Exit(code=2)
    if top_k < 1:
        typer.echo("Error: --top-k must be >= 1.", err=True)
        raise typer.Exit(code=2)

    root = _resolve_repo_root(path)
    try:
        _, chunks = load_index(root)
    except FileNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    retriever = HybridRetriever(chunks)
    results = retriever.retrieve(question, top_k=top_k)
    provider = create_answer_provider(score_threshold=threshold, dotenv_path=root / ".env")
    ans = provider.answer(question, results)

    typer.echo(f"Provider: {ans.provider_label}")
    typer.echo(ans.answer_text)
    if ans.citations:
        typer.echo("Citations:")
        for cit in ans.citations:
            typer.echo(f"  - {cit.format_compact()} [score={cit.score:.3f}]")


@app.command()
def explain(
    target: str = typer.Argument(..., help="File path or symbol name to explain."),
    path: Path = typer.Option(Path("."), "--path", "-p", help="Indexed repository root."),
) -> None:
    """Explain a file or symbol using static AST analysis only."""
    if not target.strip():
        typer.echo("Error: target must not be empty.", err=True)
        raise typer.Exit(code=2)

    root = _resolve_repo_root(path)
    try:
        res = explain_target(root, target)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if not res.found:
        typer.echo(f"Error: target not found in index: {target}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Target: {res.symbol} ({res.kind})")
    typer.echo(f"Location: {res.file_path}:{res.start_line}-{res.end_line}")
    typer.echo(f"Signature: {res.signature or '(none)'}")
    typer.echo(f"Docstring: {res.docstring or '(none)'}")
    typer.echo(f"Imports: {', '.join(res.imports) if res.imports else '(none)'}")
    typer.echo(f"Callers: {', '.join(res.callers) if res.callers else '(none)'}")
    typer.echo(f"Note: {res.note}")


@app.command()
def untested(
    path: Path = typer.Option(Path("."), "--path", "-p", help="Indexed repository root."),
) -> None:
    """List public symbols with no detected test reference (heuristic suggestions)."""
    root = _resolve_repo_root(path)
    try:
        report = find_untested_symbols(root)
    except FileNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Mode: {report.label}")
    typer.echo(
        f"Public symbols: {report.total_public_symbols} | "
        f"Referenced in tests: {report.tested_symbols} | "
        f"Untested (heuristic): {len(report.untested_symbols)}"
    )
    for item in report.untested_symbols:
        typer.echo(
            f"- {item.file_path}:{item.start_line}-{item.end_line} {item.symbol} ({item.kind})"
        )
        for idea in item.suggested_tests:
            typer.echo(f"    * Suggestion: {idea}")


@app.command()
def stats(
    path: Path = typer.Option(Path("."), "--path", "-p", help="Indexed repository root."),
) -> None:
    """Display summary statistics for the persisted .codeqa/ index."""
    root = _resolve_repo_root(path)
    try:
        metadata, chunks = load_index(root)
    except FileNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    kinds = Counter(c.kind for c in chunks)
    typer.echo(f"Root: {metadata.root_path}")
    typer.echo(f"Files: {metadata.file_count} | Chunks: {metadata.chunk_count}")
    typer.echo(f"Updated: {metadata.updated_at.isoformat()}")
    if kinds:
        breakdown = ", ".join(f"{k}={v}" for k, v in sorted(kinds.items()))
        typer.echo(f"Chunk kinds: {breakdown}")


def main() -> None:
    """CLI entrypoint."""
    app()


if __name__ == "__main__":
    main()
