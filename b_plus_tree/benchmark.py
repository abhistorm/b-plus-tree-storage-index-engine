"""Honest benchmarks: B+ tree vs ``dict`` vs sorted list (``bisect``).

The baselines are deliberately strong.  A CPython ``dict`` is a highly
optimised C hash table and is expected to win point lookups and inserts;
a sorted Python list wins scans but pays O(n) memmove on every insert.
The B+ tree's case is ordered access (range/prefix scans, iteration in
key order) with logarithmic updates -- the trade-off a storage engine
actually makes.  Numbers are measured, never estimated.
"""
from __future__ import annotations

import bisect
import gc
import random
import sys
import time
from typing import Callable

from .tree import BPlusTree


class SortedListIndex:
    """Baseline: two parallel sorted lists maintained with bisect."""

    def __init__(self):
        self.keys: list = []
        self.values: list = []

    def insert(self, key, value):
        idx = bisect.bisect_left(self.keys, key)
        if idx < len(self.keys) and self.keys[idx] == key:
            self.values[idx] = value
        else:
            self.keys.insert(idx, key)
            self.values.insert(idx, value)

    def get(self, key, default=None):
        idx = bisect.bisect_left(self.keys, key)
        if idx < len(self.keys) and self.keys[idx] == key:
            return self.values[idx]
        return default

    def delete(self, key):
        idx = bisect.bisect_left(self.keys, key)
        if idx < len(self.keys) and self.keys[idx] == key:
            del self.keys[idx]
            del self.values[idx]
            return True
        return False

    def range_scan(self, start, end):
        lo = bisect.bisect_left(self.keys, start)
        hi = bisect.bisect_right(self.keys, end)
        return list(zip(self.keys[lo:hi], self.values[lo:hi]))


def _time(fn: Callable[[], object], reps: int = 1) -> float:
    """Wall time of fn(); with reps > 1 return the best (least noisy) run.

    Best-of is used only for non-mutating operations (lookups, scans,
    bulk load); mutating insert/delete runs are timed once.
    """
    best = float("inf")
    for _ in range(reps):
        gc.disable()
        try:
            start = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - start)
        finally:
            gc.enable()
    return best


def deep_size(obj, seen=None) -> int:
    """Approximate in-memory size via sys.getsizeof over containers/nodes."""
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    size = sys.getsizeof(obj)
    if isinstance(obj, dict):
        size += sum(deep_size(k, seen) + deep_size(v, seen) for k, v in obj.items())
    elif isinstance(obj, (list, tuple)):
        size += sum(deep_size(v, seen) for v in obj)
    elif hasattr(obj, "__slots__"):
        for slot in obj.__slots__:
            if slot == "next":
                continue  # avoid double counting the leaf chain
            size += deep_size(getattr(obj, slot), seen)
    return size


def tree_memory(tree: BPlusTree) -> int:
    total, seen = 0, set()
    stack = [tree.root]
    while stack:
        node = stack.pop()
        total += deep_size(node, seen)
        if not node.is_leaf:
            stack.extend(node.children)
    return total


def run_benchmarks(sizes=(1_000, 10_000, 50_000, 100_000), order=32,
                   seed=42, scan_width=1_000) -> dict:
    """Run the full benchmark suite; return a JSON-serialisable dict."""
    rng = random.Random(seed)
    results = {"order": order, "seed": seed, "scan_width": scan_width, "sizes": {}}

    for n in sizes:
        keys = list(range(n))
        shuffled = keys[:]
        rng.shuffle(shuffled)
        lookup_keys = [rng.randrange(n) for _ in range(min(n, 20_000))]
        delete_keys = shuffled[: max(1, n // 2)]
        entry = {}

        # ---- B+ tree -------------------------------------------------
        tree = BPlusTree(order=order)
        entry["bptree_insert_s"] = _time(lambda: [tree.insert(k, k * 2) for k in shuffled])
        entry["bptree_lookup_s"] = _time(lambda: [tree.get(k) for k in lookup_keys], reps=3)
        entry["bptree_scan_s"] = _time(
            lambda: list(tree.range_scan(n // 2, n // 2 + scan_width - 1)))
        entry["bptree_memory_bytes"] = tree_memory(tree)
        entry["bptree_stats"] = tree.stats()
        entry["bptree_delete_s"] = _time(lambda: [tree.delete(k) for k in delete_keys])
        assert len(tree) == n - len(delete_keys)

        # bulk load (sorted input)
        bulk = {}
        bulk_tree = BPlusTree.bulk_load([(k, k * 2) for k in keys], order=order,
                                        presorted=True)
        bulk["bptree_bulk_load_s"] = _time(
            lambda: BPlusTree.bulk_load([(k, k * 2) for k in keys], order=order,
                                        presorted=True), reps=3)
        bulk["bptree_bulk_stats"] = bulk_tree.stats()
        entry.update(bulk)

        # ---- dict ----------------------------------------------------
        d: dict = {}
        entry["dict_insert_s"] = _time(lambda: [d.__setitem__(k, k * 2) for k in shuffled])
        entry["dict_lookup_s"] = _time(lambda: [d.get(k) for k in lookup_keys], reps=3)
        # dict has no ordered scan: filtering every key is the honest cost
        entry["dict_scan_s"] = _time(
            lambda: [(k, d[k]) for k in d if n // 2 <= k < n // 2 + scan_width])
        entry["dict_memory_bytes"] = deep_size(d)
        entry["dict_delete_s"] = _time(lambda: [d.pop(k, None) for k in delete_keys])

        # ---- sorted list ---------------------------------------------
        sl = SortedListIndex()
        entry["sortedlist_insert_s"] = _time(lambda: [sl.insert(k, k * 2) for k in shuffled])
        entry["sortedlist_lookup_s"] = _time(lambda: [sl.get(k) for k in lookup_keys], reps=3)
        entry["sortedlist_scan_s"] = _time(
            lambda: sl.range_scan(n // 2, n // 2 + scan_width - 1))
        entry["sortedlist_memory_bytes"] = deep_size(sl.keys) + deep_size(sl.values)
        entry["sortedlist_delete_s"] = _time(lambda: [sl.delete(k) for k in delete_keys])

        entry["n"] = n
        entry["lookup_ops"] = len(lookup_keys)
        entry["delete_ops"] = len(delete_keys)
        results["sizes"][str(n)] = entry
        print(f"n={n:>7,} done")

    # range-scan latency vs width at the largest size
    n = max(sizes)
    tree = BPlusTree.bulk_load([(k, k * 2) for k in range(n)], order=order, presorted=True)
    sl = SortedListIndex()
    sl.keys, sl.values = list(range(n)), [k * 2 for k in range(n)]
    d = {k: k * 2 for k in range(n)}
    widths = [10, 100, 1_000, 5_000, 10_000]
    scan = {"n": n, "widths": widths, "bptree_s": [], "sortedlist_s": [], "dict_s": []}
    for w in widths:
        reps = max(5, 50_000 // w)
        scan["bptree_s"].append(_time(
            lambda w=w: [list(tree.range_scan(0, w - 1)) for _ in range(reps)], reps=3) / reps)
        scan["sortedlist_s"].append(_time(
            lambda w=w: [sl.range_scan(0, w - 1) for _ in range(reps)], reps=3) / reps)
        scan["dict_s"].append(_time(
            lambda w=w: [[(k, d[k]) for k in d if k < w] for _ in range(reps)], reps=3) / reps)
    results["range_scan_vs_width"] = scan
    return results
