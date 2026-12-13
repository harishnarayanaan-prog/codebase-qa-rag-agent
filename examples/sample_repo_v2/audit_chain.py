"""Tamper-evident append-only audit trail using chained SHA-256 hashes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    actor: str
    action: str
    prev_hash: str
    entry_hash: str


class ChainedAuditLog:
    """Links each recorded event to the cryptographic digest of its predecessor."""

    def __init__(self) -> None:
        self._entries: list[AuditEntry] = []

    def append_event(self, actor: str, action: str) -> AuditEntry:
        """Record an action and link its hash to the previous log entry."""
        prev = self._entries[-1].entry_hash if self._entries else "0" * 64
        seq = len(self._entries)
        payload = json.dumps({"seq": seq, "actor": actor, "action": action, "prev": prev}, sort_keys=True)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        entry = AuditEntry(seq=seq, actor=actor, action=action, prev_hash=prev, entry_hash=digest)
        self._entries.append(entry)
        return entry

    def verify_integrity(self) -> bool:
        """Recompute all chained digests to detect any historical modification."""
        expected_prev = "0" * 64
        for entry in self._entries:
            if entry.prev_hash != expected_prev:
                return False
            payload = json.dumps(
                {"seq": entry.seq, "actor": entry.actor, "action": entry.action, "prev": entry.prev_hash},
                sort_keys=True,
            )
            if hashlib.sha256(payload.encode("utf-8")).hexdigest() != entry.entry_hash:
                return False
            expected_prev = entry.entry_hash
        return True
