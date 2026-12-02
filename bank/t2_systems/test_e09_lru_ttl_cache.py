import ast
import inspect

import e09_lru_ttl_cache
from e09_lru_ttl_cache import LRUCache


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _names(mod):
    tree = ast.parse(inspect.getsource(mod))
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            out.update(a.name for a in n.names)
            out.add(getattr(n, "module", None) or "")
    return out


def test_no_ordereddict():
    names = _names(e09_lru_ttl_cache)
    assert "OrderedDict" not in names and "functools" not in names and "lru_cache" not in names


def test_lru_order_and_eviction():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("a") == 1  # a is now most recent
    c.put("c", 3)  # evicts b
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3
    assert len(c) == 2 and c.evictions == 1


def test_update_refreshes_recency():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    c.put("a", 10)
    c.put("c", 3)  # evicts b, not a
    assert c.get("a") == 10 and c.get("b", "miss") == "miss"


def test_ttl_expiry():
    clk = FakeClock()
    c = LRUCache(3, ttl=5.0, clock=clk)
    c.put("a", 1)
    clk.t = 4.9
    assert c.get("a") == 1
    clk.t = 5.0
    assert c.get("a") is None and len(c) == 0
    c.put("b", 2)
    clk.t = 8.0
    c.put("b", 3)  # refreshes TTL to 13
    clk.t = 12.0
    assert c.get("b") == 3
    assert c.evictions == 0


def test_capacity_one_stress():
    c = LRUCache(1)
    for i in range(1000):
        c.put(i, i)
    assert len(c) == 1 and c.get(999) == 999 and c.evictions == 999
