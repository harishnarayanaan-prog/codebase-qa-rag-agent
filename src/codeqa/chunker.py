"""AST-based Python chunker and line-window fallback chunker."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

from codeqa.models import Chunk, ChunkKind
from codeqa.secrets import redact_secrets

DEFAULT_WINDOW_LINES = 40
DEFAULT_OVERLAP_LINES = 10


def _make_chunk_id(file_path: str, qualified_name: str, start_line: int, end_line: int) -> str:
    raw = f"{file_path}::{qualified_name}::{start_line}-{end_line}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _extract_imports(tree: ast.Module) -> list[str]:
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            prefix = "." * node.level + mod
            for alias in node.names:
                imports.append(f"{prefix}.{alias.name}" if prefix else alias.name)
    # Deduplicate preserving order
    return list(dict.fromkeys(imports))


def _format_signature(node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    if isinstance(node, ast.ClassDef):
        bases = [ast.unparse(b) for b in node.bases]
        if bases:
            return f"class {node.name}({', '.join(bases)})"
        return f"class {node.name}"

    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args_str = ast.unparse(node.args)
    ret_str = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    return f"{prefix} {node.name}({args_str}){ret_str}"


def _node_start_line(node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    if node.decorator_list:
        return min(d.lineno for d in node.decorator_list)
    return node.lineno


def chunk_text_fallback(
    file_path: str,
    text: str,
    window_lines: int = DEFAULT_WINDOW_LINES,
    overlap_lines: int = DEFAULT_OVERLAP_LINES,
) -> list[Chunk]:
    """Split text into overlapping line-window chunks."""
    if window_lines < 1:
        raise ValueError("window_lines must be >= 1")
    if overlap_lines < 0 or overlap_lines >= window_lines:
        raise ValueError("overlap_lines must be >= 0 and < window_lines")

    lines = text.splitlines()
    if not lines:
        return [
            Chunk(
                chunk_id=_make_chunk_id(file_path, "lines:1-1", 1, 1),
                file_path=file_path,
                symbol="lines:1-1",
                qualified_name=f"{file_path}:1-1",
                kind="text",
                start_line=1,
                end_line=1,
                content="",
                is_fallback=True,
            )
        ]

    chunks: list[Chunk] = []
    step = window_lines - overlap_lines
    total = len(lines)
    start_idx = 0

    while start_idx < total:
        end_idx = min(start_idx + window_lines, total)
        start_line = start_idx + 1
        end_line = end_idx
        symbol = f"lines:{start_line}-{end_line}"
        snippet = redact_secrets("\n".join(lines[start_idx:end_idx]))
        chunks.append(
            Chunk(
                chunk_id=_make_chunk_id(file_path, symbol, start_line, end_line),
                file_path=file_path,
                symbol=symbol,
                qualified_name=f"{file_path}:{start_line}-{end_line}",
                kind="text",
                start_line=start_line,
                end_line=end_line,
                content=snippet,
                is_fallback=True,
            )
        )
        if end_idx >= total:
            break
        start_idx += step

    return chunks


def _collect_ast_chunks(
    body: list[ast.stmt],
    lines: list[str],
    file_path: str,
    scope: list[str],
    parent_is_class: bool,
    imports: list[str],
    out: list[Chunk],
) -> None:
    for node in body:
        if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        start_line = _node_start_line(node)
        end_line = node.end_lineno or node.lineno
        qualified = ".".join([*scope, node.name])
        if isinstance(node, ast.ClassDef):
            kind: ChunkKind = "class"
        elif isinstance(node, ast.AsyncFunctionDef):
            kind = "async_method" if parent_is_class else "async_function"
        else:
            kind = "method" if parent_is_class else "function"

        raw_content = "\n".join(lines[start_line - 1 : end_line])
        docstring = redact_secrets(ast.get_docstring(node) or "")
        out.append(
            Chunk(
                chunk_id=_make_chunk_id(file_path, qualified, start_line, end_line),
                file_path=file_path,
                symbol=node.name,
                qualified_name=qualified,
                kind=kind,
                start_line=start_line,
                end_line=end_line,
                content=redact_secrets(raw_content),
                signature=_format_signature(node),
                docstring=docstring,
                imports=imports,
                is_fallback=False,
            )
        )
        _collect_ast_chunks(
            node.body,
            lines,
            file_path,
            [*scope, node.name],
            isinstance(node, ast.ClassDef),
            imports,
            out,
        )


def chunk_python_source(
    file_path: str,
    source: str,
    window_lines: int = DEFAULT_WINDOW_LINES,
    overlap_lines: int = DEFAULT_OVERLAP_LINES,
) -> list[Chunk]:
    """Parse Python source with ast (never importing/executing it); fallback on syntax errors."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return chunk_text_fallback(
            file_path,
            source,
            window_lines=window_lines,
            overlap_lines=overlap_lines,
        )

    lines = source.splitlines()
    total_lines = max(1, len(lines))
    module_name = Path(file_path).with_suffix("").as_posix().replace("/", ".")
    imports = _extract_imports(tree)
    module_doc = redact_secrets(ast.get_docstring(tree) or "")

    # Module chunk includes top-level code (or full source up to 120 lines if compact)
    if len(lines) <= 120:
        module_content = redact_secrets(source)
    else:
        occupied: set[int] = set()
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                s = _node_start_line(node)
                e = node.end_lineno or node.lineno
                occupied.update(range(s, e + 1))
        top_lines = [line for idx, line in enumerate(lines, start=1) if idx not in occupied]
        module_content = redact_secrets("\n".join(top_lines[:120]))

    chunks: list[Chunk] = [
        Chunk(
            chunk_id=_make_chunk_id(file_path, "<module>", 1, total_lines),
            file_path=file_path,
            symbol="<module>",
            qualified_name=module_name,
            kind="module",
            start_line=1,
            end_line=total_lines,
            content=module_content,
            signature=f"module {module_name}",
            docstring=module_doc,
            imports=imports,
            is_fallback=False,
        )
    ]

    _collect_ast_chunks(
        tree.body,
        lines,
        file_path,
        scope=[],
        parent_is_class=False,
        imports=imports,
        out=chunks,
    )
    return chunks


def chunk_file(
    rel_path: Path,
    text: str,
    window_lines: int = DEFAULT_WINDOW_LINES,
    overlap_lines: int = DEFAULT_OVERLAP_LINES,
) -> list[Chunk]:
    """Chunk a repository file using Python AST for .py files or line windows otherwise."""
    rel_posix = rel_path.as_posix()
    if rel_path.suffix.lower() == ".py":
        return chunk_python_source(
            rel_posix,
            text,
            window_lines=window_lines,
            overlap_lines=overlap_lines,
        )
    return chunk_text_fallback(
        rel_posix,
        text,
        window_lines=window_lines,
        overlap_lines=overlap_lines,
    )
