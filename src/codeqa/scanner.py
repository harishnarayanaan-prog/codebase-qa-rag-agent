"""Read-only, traversal-safe repository scanner for codeqa."""

from __future__ import annotations

import fnmatch
import os
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from codeqa.secrets import is_secret_path

DEFAULT_MAX_FILE_BYTES = 512 * 1024  # 512 KiB

BUILTIN_EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        "dist",
        "build",
        ".codeqa",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        "htmlcov",
    }
)

BUILTIN_EXCLUDED_EXTENSIONS = frozenset(
    {
        ".pyc",
        ".pyo",
        ".pyd",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
        ".bin",
        ".o",
        ".a",
        ".lib",
        ".whl",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".bmp",
        ".webp",
        ".ico",
        ".svg",
        ".pdf",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
        ".mp3",
        ".mp4",
        ".wav",
        ".sqlite",
        ".db",
    }
)


@dataclass(frozen=True)
class GitIgnoreRule:
    """A single parsed .gitignore rule."""

    pattern: str
    negated: bool
    dir_only: bool
    anchored: bool
    base_rel: str


@dataclass
class ScanResult:
    """Result of scanning a repository directory."""

    root: Path
    files: list[Path] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)


def resolve_safe_path(root: Path, target: Path | str) -> Path:
    """Resolve target under root and raise ValueError if it escapes root."""
    root_resolved = root.resolve(strict=True)
    candidate = Path(target)
    if not candidate.is_absolute():
        candidate = root_resolved / candidate
    resolved = candidate.resolve(strict=False)
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Path traversal refused outside repository root: {target}")
    return resolved


def _is_link_or_junction(path: Path) -> bool:
    is_junction = getattr(os.path, "isjunction", None)
    return path.is_symlink() or (callable(is_junction) and bool(is_junction(path)))


def _resolves_inside_root(path: Path, root_resolved: Path) -> bool:
    try:
        resolved = path.resolve(strict=False)
    except OSError:
        return False
    return resolved.is_relative_to(root_resolved)


def _parse_gitignore(gitignore_path: Path, base_rel: str) -> list[GitIgnoreRule]:
    rules: list[GitIgnoreRule] = []
    try:
        lines = gitignore_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return rules
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:].strip()
        if not line:
            continue
        dir_only = line.endswith("/")
        if dir_only:
            line = line.rstrip("/")
        anchored = line.startswith("/")
        if anchored:
            line = line.lstrip("/")
        if not line:
            continue
        rules.append(
            GitIgnoreRule(
                pattern=line,
                negated=negated,
                dir_only=dir_only,
                anchored=anchored,
                base_rel=base_rel,
            )
        )
    return rules


def _rule_matches(rule: GitIgnoreRule, rel_posix: str, is_dir: bool) -> bool:
    if rule.dir_only and not is_dir:
        return False
    if rule.base_rel:
        prefix = f"{rule.base_rel}/"
        if not rel_posix.startswith(prefix):
            return False
        sub_rel = rel_posix[len(prefix) :]
    else:
        sub_rel = rel_posix

    if not sub_rel:
        return False

    name = PurePosixPath(sub_rel).name
    pattern = rule.pattern

    if "/" in pattern or rule.anchored:
        if fnmatch.fnmatch(sub_rel, pattern):
            return True
        if pattern.startswith("**/"):
            tail = pattern[3:]
            return fnmatch.fnmatch(sub_rel, tail) or fnmatch.fnmatch(name, tail)
        return False

    if fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(sub_rel, pattern):
        return True
    # Also ignore children inside an ignored directory segment
    parts = PurePosixPath(sub_rel).parts
    return any(fnmatch.fnmatch(part, pattern) for part in parts[:-1])


def _is_gitignored(rules: list[GitIgnoreRule], rel_posix: str, is_dir: bool) -> bool:
    ignored = False
    for rule in rules:
        if _rule_matches(rule, rel_posix, is_dir):
            ignored = not rule.negated
    return ignored


def is_binary_bytes(sample: bytes) -> bool:
    """Return True if a byte sample appears to be binary rather than UTF-8 text."""
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    try:
        text = sample.decode("utf-8")
    except UnicodeDecodeError:
        return True
    control_chars = sum(1 for ch in text if ord(ch) < 32 and ch not in ("\n", "\r", "\t"))
    return (control_chars / max(len(text), 1)) > 0.15


def scan_repository(
    root: Path,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> ScanResult:
    """Walk root safely, returning relative paths of indexable text files and skip reasons."""
    root_resolved = root.resolve(strict=True)
    if not root_resolved.is_dir():
        raise NotADirectoryError(f"Repository root is not a directory: {root}")

    result = ScanResult(root=root_resolved)
    rules: list[GitIgnoreRule] = []
    root_gitignore = root_resolved / ".gitignore"
    if root_gitignore.is_file() and _resolves_inside_root(root_gitignore, root_resolved):
        rules.extend(_parse_gitignore(root_gitignore, ""))

    for current_dir, dirnames, filenames in os.walk(root_resolved, topdown=True, followlinks=False):
        current_path = Path(current_dir)
        rel_dir = current_path.relative_to(root_resolved)
        rel_dir_posix = "" if rel_dir == Path(".") else rel_dir.as_posix()

        if rel_dir_posix:
            nested_gitignore = current_path / ".gitignore"
            if nested_gitignore.is_file() and _resolves_inside_root(
                nested_gitignore, root_resolved
            ):
                rules.extend(_parse_gitignore(nested_gitignore, rel_dir_posix))

        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            dpath = current_path / dname
            d_rel = f"{rel_dir_posix}/{dname}" if rel_dir_posix else dname
            if _is_link_or_junction(dpath) and not _resolves_inside_root(dpath, root_resolved):
                result.skipped[d_rel] = "link_outside_root"
                continue
            if not _resolves_inside_root(dpath, root_resolved):
                result.skipped[d_rel] = "outside_root"
                continue
            if dname in BUILTIN_EXCLUDED_DIRS:
                result.skipped[d_rel] = "excluded_dir"
                continue
            if _is_gitignored(rules, d_rel, is_dir=True):
                result.skipped[d_rel] = "gitignore"
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            fpath = current_path / fname
            f_rel = f"{rel_dir_posix}/{fname}" if rel_dir_posix else fname
            if _is_link_or_junction(fpath) and not _resolves_inside_root(fpath, root_resolved):
                result.skipped[f_rel] = "link_outside_root"
                continue
            if not _resolves_inside_root(fpath, root_resolved):
                result.skipped[f_rel] = "outside_root"
                continue
            if is_secret_path(Path(f_rel)):
                result.skipped[f_rel] = "secret_file"
                continue
            if fpath.suffix.lower() in BUILTIN_EXCLUDED_EXTENSIONS:
                result.skipped[f_rel] = "binary_extension"
                continue
            if _is_gitignored(rules, f_rel, is_dir=False):
                result.skipped[f_rel] = "gitignore"
                continue
            try:
                size = fpath.stat().st_size
            except OSError:
                result.skipped[f_rel] = "unreadable"
                continue
            if size > max_file_bytes:
                result.skipped[f_rel] = "oversized"
                continue
            try:
                with fpath.open("rb") as fh:
                    sample = fh.read(8192)
            except OSError:
                result.skipped[f_rel] = "unreadable"
                continue
            if is_binary_bytes(sample):
                result.skipped[f_rel] = "binary_content"
                continue
            result.files.append(Path(f_rel))

    return result
