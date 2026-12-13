"""Deterministic exponential backoff with bounded jitter for transient failures."""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def compute_wait_interval(attempt: int, base_s: float = 0.5, cap_s: float = 16.0, seed: int = 0) -> float:
    """Return capped exponential delay perturbed by deterministic jitter."""
    raw = min(cap_s, base_s * (2**attempt))
    jitter = random.Random(seed + attempt).uniform(0.8, 1.2)
    return round(raw * jitter, 4)


def run_with_backoff(
    operation: Callable[[], T],
    max_attempts: int = 3,
    sleep_fn: Callable[[float], None] | None = None,
) -> T:
    """Execute a callable and retry on RuntimeError up to max_attempts."""
    last_err: Exception | None = None
    for idx in range(max_attempts):
        try:
            return operation()
        except RuntimeError as exc:
            last_err = exc
            if idx + 1 < max_attempts and sleep_fn is not None:
                sleep_fn(compute_wait_interval(idx))
    assert last_err is not None
    raise last_err
