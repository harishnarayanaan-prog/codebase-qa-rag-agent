"""Orchestrated request gateway combining throttling, caching, and audit logging."""

from __future__ import annotations

from auth_vault import SessionVault
from audit_chain import ChainedAuditLog
from lru_cache import BoundedLRUCache
from throttling import SlidingTrafficLimiter


class RequestGateway:
    """Coordinates rate caps, cached lookups, and tamper-evident logging per request."""

    def __init__(self) -> None:
        self.vault = SessionVault()
        self.limiter = SlidingTrafficLimiter(max_requests=20, window_seconds=60.0)
        self.cache: BoundedLRUCache[str, str] = BoundedLRUCache(capacity=64)
        self.audit = ChainedAuditLog()

    def handle_lookup(self, tenant_id: str, cache_key: str, now: float) -> str:
        """Enforce tenant rate limit, read/populate cache, and append an audit record."""
        self.limiter.record_or_reject(tenant_id, now)
        cached = self.cache.fetch(cache_key)
        if cached is not None:
            self.audit.append_event(tenant_id, f"cache_hit:{cache_key}")
            return cached
        computed = f"computed:{cache_key}"
        self.cache.store(cache_key, computed)
        self.audit.append_event(tenant_id, f"cache_miss:{cache_key}")
        return computed
