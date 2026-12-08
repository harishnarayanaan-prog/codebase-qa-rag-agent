"""Secret file detection and secret-string redaction for codeqa."""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path

_REDACTED = "[REDACTED]"

_SECRET_EXACT_NAMES = frozenset(
    {
        ".env",
        ".npmrc",
        ".pypirc",
        ".netrc",
        ".htpasswd",
        ".pgpass",
        "credentials",
        "aws_credentials",
    }
)

_SECRET_GLOB_PATTERNS = (
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.jks",
    "*.ppk",
    "id_rsa*",
    "id_dsa*",
    "id_ecdsa*",
    "id_ed25519*",
    "*credential*",
    "client_secret*.json",
    "service_account*.json",
    "service-account*.json",
    "secrets.json",
    "secrets.yml",
    "secrets.yaml",
    "secrets.toml",
    "secrets.ini",
    "secrets.txt",
    "secret.json",
    "secret.yml",
    "secret.yaml",
)

_ALLOWED_ENV_TEMPLATES = frozenset({".env.example", ".env.sample", ".env.template"})

_SECRET_VALUE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{16,}\b"), _REDACTED),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), _REDACTED),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), _REDACTED),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), _REDACTED),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"), _REDACTED),
    (re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"), _REDACTED),
    (re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}\b"), f"Bearer {_REDACTED}"),
)

_ASSIGNMENT_SECRET_RE = re.compile(
    r"(?i)(\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|"
    r"private[_-]?key|client[_-]?secret|password|passwd)\b\s*[:=]\s*)"
    r"(['\"])([^'\"\r\n]{8,})(\2)"
)


def is_secret_path(path: Path) -> bool:
    """Return True if the file path matches a secret, key, or credential file pattern."""
    name = path.name.lower()
    if name in _ALLOWED_ENV_TEMPLATES:
        return False
    if name in _SECRET_EXACT_NAMES or name.startswith(".env."):
        return True
    for part in path.parts[:-1]:
        if part.lower() in {".ssh", ".aws", ".gnupg"}:
            return True
    return any(fnmatch.fnmatch(name, pattern) for pattern in _SECRET_GLOB_PATTERNS)


def redact_secrets(text: str) -> str:
    """Redact API keys, tokens, private key blocks, and hardcoded secret literals."""
    redacted = text
    for pattern, replacement in _SECRET_VALUE_PATTERNS:
        redacted = pattern.sub(replacement, redacted)

    def _mask_assignment(match: re.Match[str]) -> str:
        prefix, quote, value, _ = match.groups()
        if _REDACTED in value or value.startswith("example") or value.startswith("your_"):
            return match.group(0)
        return f"{prefix}{quote}{_REDACTED}{quote}"

    return _ASSIGNMENT_SECRET_RE.sub(_mask_assignment, redacted)
