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
        # >>> SOLUTION
        self.map: dict = {}
        self.head, self.tail = _Node(), _Node()  # sentinels: head.next = most recent, tail.prev = least recent
        self.head.next, self.tail.prev = self.tail, self.head
        # <<< SOLUTION

    def _unlink(self, n):
        # >>> SOLUTION
        n.prev.next, n.next.prev = n.next, n.prev
        # <<< SOLUTION

    def _push_front(self, n):
        # >>> SOLUTION
        n.prev, n.next = self.head, self.head.next
        self.head.next.prev = n
        self.head.next = n
        # <<< SOLUTION

    def get(self, key, default=None):
        # >>> SOLUTION
        n = self.map.get(key)
        if n is None:
            return default
        if n.expires is not None and self.clock() >= n.expires:
            self._unlink(n)
            del self.map[key]
            return default
        self._unlink(n)
        self._push_front(n)
        return n.value
        # <<< SOLUTION

    def put(self, key, value) -> None:
        # >>> SOLUTION
        expires = None if self.ttl is None else self.clock() + self.ttl
        n = self.map.get(key)
        if n is not None:
            n.value, n.expires = value, expires
            self._unlink(n)
            self._push_front(n)
            return
        n = _Node(key, value, expires)
        self.map[key] = n
        self._push_front(n)
        if len(self.map) > self.capacity:
            lru = self.tail.prev
            self._unlink(lru)
            del self.map[lru.key]
            self.evictions += 1
        # <<< SOLUTION

    def __len__(self) -> int:
        # >>> SOLUTION
        return len(self.map)
        # <<< SOLUTION
