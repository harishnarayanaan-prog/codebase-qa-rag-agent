"""Job scheduling and exponential retry helpers."""

from __future__ import annotations

from collections.abc import Callable


def compute_backoff_delay(attempt: int, base_seconds: float = 0.5) -> float:
    """Compute exponential backoff delay in seconds for a retry attempt."""
    if attempt < 0:
        raise ValueError("attempt must be non-negative")
    return base_seconds * (2**attempt)


class JobRunner:
    """Registers and runs named callable jobs."""

    def __init__(self) -> None:
        self._jobs: dict[str, Callable[[], object]] = {}

    def register_job(self, name: str, fn: Callable[[], object]) -> None:
        """Register a named zero-argument job callback."""
        self._jobs[name] = fn

    def run_all(self) -> dict[str, object]:
        """Execute every registered job and return results keyed by job name."""
        return {name: fn() for name, fn in self._jobs.items()}
