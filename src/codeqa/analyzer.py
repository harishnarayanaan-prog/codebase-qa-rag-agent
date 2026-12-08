"""Static-only explain and untested-symbol analysis (never imports or executes target code)."""

from __future__ import annotations

import ast
from pathlib import Path, PurePosixPath

from codeqa.models import Chunk, ExplainResult, UntestedReport, UntestedSymbol
from codeqa.scanner import resolve_safe_path
from codeqa.store import load_index


def is_test_file(rel_posix: str) -> bool:
    """Return True if a relative POSIX path appears to be a test module."""
    p = PurePosixPath(rel_posix)
    name = p.name.lower()
    if name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py":
        return True
    return any(part.lower() in {"tests", "test"} for part in p.parts[:-1])


def _find_static_callers(
    root: Path,
    chunks: list[Chunk],
    symbol_name: str,
    def_file: str,
    def_start: int,
    def_end: int,
) -> list[str]:
    """Find static references/calls to symbol_name across indexed Python files via AST."""
    if not symbol_name or symbol_name == "<module>":
        return []

    py_files = sorted({c.file_path for c in chunks if c.file_path.endswith(".py")})
    callers: list[str] = []
    seen: set[tuple[str, int]] = set()

    for rel_posix in py_files:
        abs_path = root / rel_posix
        if not abs_path.is_file():
            continue
        try:
            source = abs_path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source)
        except (OSError, SyntaxError, ValueError):
            continue

        for node in ast.walk(tree):
            lineno: int | None = None
            kind_label = "ref"
            if isinstance(node, ast.Call):
                func = node.func
                if (isinstance(func, ast.Name) and func.id == symbol_name) or (
                    isinstance(func, ast.Attribute) and func.attr == symbol_name
                ):
                    lineno = node.lineno
                    kind_label = "call"
            elif (isinstance(node, ast.Name) and node.id == symbol_name) or (
                isinstance(node, ast.Attribute) and node.attr == symbol_name
            ):
                lineno = node.lineno

            if lineno is None:
                continue
            # Skip the definition header line itself
            if rel_posix == def_file and lineno == def_start:
                continue
            key = (rel_posix, lineno)
            if key in seen:
                continue
            seen.add(key)
            callers.append(f"{rel_posix}:{lineno} ({kind_label})")

    return callers


def explain_target(root: Path, target: str) -> ExplainResult:
    """Explain a file path or symbol using persisted index + static AST inspection."""
    root_resolved = root.resolve(strict=True)
    _, chunks = load_index(root_resolved)

    # Check if target looks like a path traversal attempt first
    if "/" in target or "\\" in target or target.endswith(".py") or ".." in target:
        try:
            resolved = resolve_safe_path(root_resolved, target)
            rel_candidate = resolved.relative_to(root_resolved).as_posix()
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
    else:
        rel_candidate = target

    # 1. Try file match
    file_chunks = [c for c in chunks if c.file_path == rel_candidate]
    if file_chunks:
        mod = next((c for c in file_chunks if c.kind == "module"), file_chunks[0])
        stem = PurePosixPath(mod.file_path).stem
        callers = _find_static_callers(
            root_resolved, chunks, stem, mod.file_path, mod.start_line, mod.end_line
        )
        return ExplainResult(
            target=target,
            found=True,
            file_path=mod.file_path,
            symbol=mod.symbol,
            kind=mod.kind,
            start_line=mod.start_line,
            end_line=mod.end_line,
            signature=mod.signature,
            docstring=mod.docstring,
            imports=mod.imports,
            callers=callers,
        )

    # 2. Try symbol match (qualified_name exact -> symbol exact)
    symbol_chunks = [c for c in chunks if c.kind not in {"module", "text"}]
    matched = [c for c in symbol_chunks if c.qualified_name == target]
    if not matched:
        matched = [c for c in symbol_chunks if c.symbol == target]

    if not matched:
        return ExplainResult(target=target, found=False)

    chosen = matched[0]
    callers = _find_static_callers(
        root_resolved,
        chunks,
        chosen.symbol,
        chosen.file_path,
        chosen.start_line,
        chosen.end_line,
    )
    return ExplainResult(
        target=target,
        found=True,
        file_path=chosen.file_path,
        symbol=chosen.qualified_name,
        kind=chosen.kind,
        start_line=chosen.start_line,
        end_line=chosen.end_line,
        signature=chosen.signature,
        docstring=chosen.docstring,
        imports=chosen.imports,
        callers=callers,
    )


def _collect_test_references(root: Path, test_files: list[str]) -> set[str]:
    refs: set[str] = set()
    for rel_posix in test_files:
        abs_path = root / rel_posix
        if not abs_path.is_file():
            continue
        try:
            source = abs_path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source)
        except (OSError, SyntaxError, ValueError):
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                refs.add(node.id)
            elif isinstance(node, ast.Attribute):
                refs.add(node.attr)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    refs.add(alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    refs.add(alias.name.split(".")[-1])
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                refs.add(node.value)
    return refs


def _suggest_tests_for_chunk(chunk: Chunk) -> list[str]:
    suggestions = [f"Add a unit test verifying normal behavior of {chunk.qualified_name}."]
    if chunk.kind in {"async_function", "async_method"}:
        suggestions.append(f"Test async execution of {chunk.qualified_name} with pytest/asyncio.")
    if "raise " in chunk.content:
        suggestions.append(
            f"Test invalid inputs / error paths to assert expected exceptions in {chunk.symbol}."
        )
    else:
        suggestions.append(f"Test boundary or empty inputs for {chunk.symbol}.")
    return suggestions


def find_untested_symbols(root: Path) -> UntestedReport:
    """Heuristically identify public symbols not referenced by any test file."""
    root_resolved = root.resolve(strict=True)
    _, chunks = load_index(root_resolved)

    test_files = sorted({c.file_path for c in chunks if is_test_file(c.file_path)})
    test_refs = _collect_test_references(root_resolved, test_files)

    public_chunks = [
        c
        for c in chunks
        if c.file_path.endswith(".py")
        and not is_test_file(c.file_path)
        and c.kind in {"class", "function", "async_function", "method", "async_method"}
        and not c.symbol.startswith("_")
    ]

    untested: list[UntestedSymbol] = []
    tested_count = 0

    for chunk in public_chunks:
        is_referenced = chunk.symbol in test_refs or chunk.qualified_name in test_refs
        if is_referenced:
            tested_count += 1
        else:
            untested.append(
                UntestedSymbol(
                    file_path=chunk.file_path,
                    symbol=chunk.qualified_name,
                    kind=chunk.kind,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    suggested_tests=_suggest_tests_for_chunk(chunk),
                )
            )

    return UntestedReport(
        total_public_symbols=len(public_chunks),
        tested_symbols=tested_count,
        untested_symbols=untested,
    )
