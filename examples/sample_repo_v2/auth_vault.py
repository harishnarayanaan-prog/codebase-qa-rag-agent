"""Session issuance, rotation, and expiry pruning for synthetic sample_repo_v2."""

from __future__ import annotations

import hashlib
import secrets
import time
from dataclasses import dataclass


@dataclass
class SessionRecord:
    session_id: str
    principal: str
    issued_at: float
    expires_at: float


class SessionVault:
    """In-memory credential vault with automatic expiry cleanup."""

    def __init__(self, ttl_seconds: int = 900) -> None:
        self.ttl_seconds = ttl_seconds
        self._sessions: dict[str, SessionRecord] = {}

    def purge_stale_entries(self, now: float | None = None) -> int:
        """Remove expired session tokens before issuing new credentials."""
        cutoff = time.time() if now is None else now
        stale_keys = [k for k, v in self._sessions.items() if v.expires_at <= cutoff]
        for key in stale_keys:
            del self._sessions[key]
        return len(stale_keys)

    def mint_token(self, principal: str, now: float | None = None) -> SessionRecord:
        """Clean expired records and generate a fresh random bearer credential."""
        ts = time.time() if now is None else now
        self.purge_stale_entries(now=ts)
        raw = secrets.token_hex(24)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        rec = SessionRecord(
            session_id=digest,
            principal=principal,
            issued_at=ts,
            expires_at=ts + self.ttl_seconds,
        )
        self._sessions[digest] = rec
        return rec
