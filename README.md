# B+ Tree Storage Index Engine

A B+ tree ordered index implemented **from scratch** in pure Python
(standard library only), the data structure at the heart of database
storage engines such as SQLite, MySQL/InnoDB and PostgreSQL. It supports
point lookups, ordered/range/prefix scans, bulk loading, and
checksummed disk persistence, and it is benchmarked honestly against
the two baselines a Python programmer would actually reach for: `dict`
and a sorted list maintained with `bisect`.

**Honest headline:** a CPython `dict` (a C hash table) beats this tree
by roughly 10x on point lookups and far more on inserts/deletes. The
tree earns its place where a dict cannot go at all: **ordered access**.
At n = 100,000 a 1,000-key range scan takes ~245 µs here versus
~10,182 µs filtering a dict (~42x faster), while inserts stay
logarithmic where a sorted list degrades to O(n) memmove per insert
(the tree passes the sorted list on insert/delete throughput between
n = 50,000 and n = 100,000).

## Features

- Configurable **order** (internal fan-out; a leaf holds `order - 1` pairs)
- Insert / update / get / delete with node **split, borrow and merge**
- **Leaf linked list**: range scans descend once, then walk leaves
- Range scans with independent inclusive/exclusive bounds, forward or reverse
- **Prefix scans** for string keys (contiguous block, early exit)
- **Bottom-up bulk loading** in O(n) with near-100% leaf fill
- **Persistence** to disk with magic header, format version, payload
  length and **CRC-32 checksum**; corruption/truncation is detected and
  raises `CorruptionError` instead of returning wrong data
- Dict-like protocol: `tree[k]`, `k in tree`, `len(tree)`, iteration in
  key order, `pop`, `update`, `clear`, `min_key` / `max_key`
- `stats()` (height, node counts, fill factor) and `validate()` which
  checks every structural invariant

## Quick start

```python
from b_plus_tree import BPlusTree, save, load

tree = BPlusTree(order=32)
tree.insert("user:1042", {"name": "Asha"})
tree["user:1043"] = {"name": "Ravi"}
tree.get("user:1042")                      # {'name': 'Asha'}
list(tree.range_scan("user:1000", "user:1999"))
list(tree.prefix_scan("user:"))            # all user keys, in order
tree.delete("user:1042")

# Bulk load + persistence with integrity checking
big = BPlusTree.bulk_load([(i, i * i) for i in range(100_000)],
                          order=32, presorted=True)
save(big, "index.bpt")
restored = load("index.bpt")               # CRC verified on load
print(restored.stats())
```

## Benchmark results (real measurements, synthetic keys)

Method: integer keys `0..n-1` inserted in shuffled order (seed 42),
value `2*k`, order 32, Python 3.12 on a shared-CPU Linux VM, so
absolute numbers carry run-to-run variance; ratios are the point.
Lookups/scans/bulk-load are best-of-3; mutating insert/delete runs are
timed once. Reproduce with `python experiments/run_benchmarks.py`
(raw output in `results/benchmarks.json`).

### Throughput (ops/second, higher is better)

| n | op | B+ tree | dict | sorted list |
|---:|---|---:|---:|---:|
| 1,000 | insert | 289,802 | 6,354,209 | 1,473,147 |
| 1,000 | lookup | 1,651,940 | 18,439,298 | 2,813,074 |
| 1,000 | delete | 214,727 | 12,820,842 | 1,458,517 |
| 10,000 | insert | 60,017 | 6,826,181 | 142,436 |
| 10,000 | lookup | 1,331,702 | 14,021,883 | 2,092,347 |
| 10,000 | delete | 56,153 | 15,005,552 | 580,723 |
| 50,000 | insert | 45,698 | 5,346,739 | 50,700 |
| 50,000 | lookup | 957,121 | 8,667,565 | 1,549,125 |
| 50,000 | delete | 35,969 | 7,325,619 | 79,141 |
| 100,000 | insert | 39,921 | 1,381,798 | 22,830 |
| 100,000 | lookup | 818,870 | 8,158,706 | 1,337,664 |
| 100,000 | delete | 31,260 | 6,081,869 | 26,071 |

Reading the table honestly:

- **dict wins every point operation**, by ~10x on lookup and up to
  ~100x on insert/delete at moderate n. That is expected: it is a
  C-implemented hash table with no ordering to maintain.
- **Sorted list wins while it fits in cache-friendly memmove**, then
  its O(n) insert/delete cost takes over: at n = 100,000 the B+ tree
  is ~1.7x faster on insert and ~1.2x on delete, and the gap widens
  with n.
- B+ tree lookup stays near ~0.8-1.7M ops/s because height only grows
  from 3 (n = 1,000) to 4 (n = 100,000) at order 32.

![Throughput comparison](docs/images/throughput_comparison.png)

### Range scans and memory

1,000-key range scan latency (µs, lower is better) and memory per key
(`sys.getsizeof` deep estimate, bytes/key):

| n | B+ tree scan | dict filter scan | sorted-list scan | B+ tree B/key | dict B/key | sorted list B/key |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 90.0 | 121.8 | 30.0 | 79.8 | 89.3 | 73.7 |
| 10,000 | 169.3 | 1,062.3 | 63.1 | 83.3 | 85.1 | 73.0 |
| 50,000 | 188.0 | 4,830.3 | 63.3 | 83.5 | 108.4 | 73.8 |
| 100,000 | 244.8 | 10,182.4 | 72.6 | 83.6 | 108.4 | 72.0 |

The dict scan is O(n) because it must filter every key; the tree and
sorted list only touch the matching window. The sorted list is the
fastest scanner (contiguous arrays) and leanest in memory; the tree
trades ~12% more memory than the sorted list for logarithmic updates,
and uses less memory per key than dict at n >= 50,000.

Range-scan latency vs width at n = 100,000 (µs per scan):

| width | 10 | 100 | 1,000 | 5,000 | 10,000 |
|---|---:|---:|---:|---:|---:|
| B+ tree | 2.4 | 15.8 | 313.3 | 826.6 | 1,683.4 |
| sorted list | 1.5 | 6.9 | 106.1 | 290.1 | 598.4 |
| dict (filter) | 5,659.4 | 4,455.9 | 5,951.6 | 8,892.4 | 2,961.8 |

![Range-scan latency](docs/images/range_scan_latency.png)

### Tree shape, bulk loading, persistence

- Height 3 at n = 1,000 and 10,000; height 4 at n = 50,000 and
  100,000 (order 32). Random inserts settle at **~0.70 leaf fill
  factor**, the classic B-tree steady state.
- **Bulk loading** 100,000 sorted keys takes **40.5 ms** versus
  2,505 ms of one-by-one inserts (~62x faster), with leaf fill factor
  ~1.000 instead of 0.697 and 3,332 nodes instead of 4,851.
- **Persistence**: a bulk-loaded 50,000-key tree serialises to
  **358,993 bytes (7.18 bytes/key)** including header and CRC-32, and
  round-trips with identical structure and contents.

![Tree shape vs n](docs/images/tree_stats_vs_n.png)

## Correctness

- **66 unit tests, all passing** (`python -m unittest discover -s tests`).
- Property/oracle tests run **tens of thousands of random
  insert/delete/update/get/range operations** (orders 4, 16, 64, plus
  string keys) checked step-by-step against a `dict` oracle, with
  `validate()` asserting sortedness, occupancy bounds, separator
  correctness, uniform leaf depth and leaf-chain integrity.
- A separate **60,000-operation oracle stress** (order 8, keyspace
  5,000, 14,942 point-get checks) passes with a final size of 3,025
  keys, height 5 and 0.691 leaf fill.
- Persistence tests flip payload/header bytes, truncate and append
  garbage; every corruption is detected via CRC/length checks.

## Design notes

- Internal separators always equal the minimum key of the right
  subtree; they are recomputed from child minima after every
  structural change, so split/borrow/merge cannot leave stale
  separators (the classic B+ tree bug source).
- Delete borrows from a sibling when possible and merges otherwise,
  with root shrink when the root collapses to one child.
- Bulk loading chunks leaves/internal nodes as evenly as possible
  (balanced chunking), which guarantees minimum occupancy without a
  fix-up pass.
- Persistence stores the node structure itself (not just items), so a
  loaded tree has exactly the saved shape; leaf links are rebuilt and
  invariants re-validated on load. Payloads use `pickle`: only load
  files from trusted sources.

## Limitations

- Pure Python: point operations will never beat C `dict`; this is a
  learning/reference storage engine, not a production database.
- In-memory only, single-threaded, no transactions/WAL, no concurrent
  access control, no page cache or mmap; persistence is whole-file.
- Keys must be mutually comparable; values must be pickleable to persist.
- Reverse range scans materialise the bounded result before yielding.

## Project layout

```
b_plus_tree/
  node.py         leaf / internal node types
  tree.py         B+ tree core: split/borrow/merge, scans, bulk load, stats
  persistence.py  checksummed serialisation (CRC-32, corruption detection)
  benchmark.py    dict / sorted-list baselines and the benchmark suite
experiments/run_benchmarks.py   benchmarks + oracle stress + plots
tests/            66 unit, oracle and persistence tests
results/benchmarks.json         raw measured numbers behind this README
docs/images/      plots generated from the actual benchmark run
```

## License

MIT. See [LICENSE](LICENSE).
