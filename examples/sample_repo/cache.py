"""In-memory bounded LRU cache implementation."""

from __future__ import annotations

from collections import OrderedDict


class LRUCache:
    """Least-recently-used key-value cache with fixed capacity."""

    def __init__(self, capacity: int = 128) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._items: OrderedDict[str, object] = OrderedDict()

    def get(self, key: str) -> object | None:
        """Fetch key and mark it as most recently used."""
        if key not in self._items:
            return None
        self._items.move_to_end(key)
        return self._items[key]

    def put(self, key: str, value: object) -> None:
        """Insert or update key and evict oldest item when capacity is exceeded."""
        if key in self._items:
            self._items.move_to_end(key)
        self._items[key] = value
        if len(self._items) > self.capacity:
            self._items.popitem(last=False)
