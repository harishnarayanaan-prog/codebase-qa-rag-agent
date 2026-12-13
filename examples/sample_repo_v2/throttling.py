"""Sliding-window traffic throttling and quota accounting."""

from __future__ import annotations

from collections import deque


class QuotaExceededError(RuntimeError):
    """Raised when a caller exhausts its permitted request budget."""


class SlidingTrafficLimiter:
    """Enforces per-tenant request caps over a rolling time horizon."""

    def __init__(self, max_requests: int, window_seconds: float) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}

    def record_or_reject(self, tenant_id: str, now: float) -> int:
        """Evict aged timestamps and raise if tenant exceeds the cap."""
        bucket = self._buckets.setdefault(tenant_id, deque())
        floor = now - self.window_seconds
        while bucket and bucket[0] <= floor:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            raise QuotaExceededError(f"Tenant {tenant_id} exceeded {self.max_requests} calls")
        bucket.append(now)
        return self.max_requests - len(bucket)
