"""E09: LRU cache with optional time-to-live, O(1) get and put.

Reported: Physical Intelligence ("implementing a cache from scratch", 1 h hand-coding round). Budget: 30 min.
Interview rule: no OrderedDict, no functools. A dict + your own doubly linked list.
"""
import time


class _Node:
    __slots__ = ("key", "value", "expires", "prev", "next")

    def __init__(self, key=None, value=None, expires=None):
        self.key, self.value, self.expires = key, value, expires
        self.prev = self.next = None


class LRUCache:
    """get(key, default) returns the value and marks it most recently used; an expired entry counts as
    missing (and is removed). put(key, value) inserts or updates (update also refreshes recency and TTL);
    when over capacity, evicts the least recently used entry. `evictions` counts capacity evictions only.
    clock: a zero-arg callable returning seconds (tests pass a fake clock)."""

    def __init__(self, capacity: int, ttl: float | None = None, clock=time.monotonic):
        assert capacity > 0
        self.capacity, self.ttl, self.clock = capacity, ttl, clock
        self.evictions = 0
        raise NotImplementedError("TODO")

    def _unlink(self, n):
        raise NotImplementedError("TODO")

    def _push_front(self, n):
        raise NotImplementedError("TODO")

    def get(self, key, default=None):
        raise NotImplementedError("TODO")

    def put(self, key, value) -> None:
        raise NotImplementedError("TODO")

    def __len__(self) -> int:
        raise NotImplementedError("TODO")
