"""Run benchmarks + oracle stress, save JSON, and render README plots.

Usage:  python experiments/run_benchmarks.py
Outputs: results/benchmarks.json and docs/images/*.png
All data is synthetic (integer keys generated in-process); timings are
real wall-clock measurements on the machine that runs this script.
"""
from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from b_plus_tree import BPlusTree, load, save
from b_plus_tree.benchmark import run_benchmarks

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "docs" / "images"


def oracle_stress(ops=60_000, order=8, seed=7) -> dict:
    """Random insert/delete/update/get checked against a dict oracle."""
    rng = random.Random(seed)
    tree, oracle = BPlusTree(order=order), {}
    checks = 0
    for step in range(ops):
        key = rng.randrange(5_000)
        roll = rng.random()
        if roll < 0.45:
            tree.insert(key, step)
            oracle[key] = step
        elif roll < 0.75:
            expected = key in oracle
            assert tree.delete(key) == expected
            oracle.pop(key, None)
        else:
            assert tree.get(key) == oracle.get(key)
            checks += 1
        if step % 5_000 == 0:
            assert dict(tree.items()) == oracle
            tree.validate()
    assert dict(tree.items()) == oracle
    tree.validate()
    return {"ops": ops, "order": order, "get_checks": checks,
            "final_size": len(tree), "stats": tree.stats()}


def persistence_check(n=50_000, order=32) -> dict:
    tree = BPlusTree.bulk_load([(k, k * 2) for k in range(n)], order=order, presorted=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tree.bpt"
        size = save(tree, path)
        loaded = load(path)
    assert dict(loaded.items()) == dict(tree.items())
    return {"n": n, "file_bytes": size, "bytes_per_key": size / n}


def plots(results: dict) -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    sizes = sorted(int(s) for s in results["sizes"])
    labels = [f"{s:,}" for s in sizes]
    x = np.arange(len(sizes))
    width = 0.27

    # 1. throughput comparison (insert / lookup / delete at each size)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=False)
    for ax, op, ops_key in [(axes[0], "insert", "n"),
                            (axes[1], "lookup", "lookup_ops"),
                            (axes[2], "delete", "delete_ops")]:
        for i, impl in enumerate(["bptree", "dict", "sortedlist"]):
            rates = [results["sizes"][str(s)][ops_key] /
                     results["sizes"][str(s)][f"{impl}_{op}_s"] for s in sizes]
            ax.bar(x + (i - 1) * width, rates, width, label=impl)
        ax.set_title(f"{op} throughput")
        ax.set_xticks(x, labels, rotation=30)
        ax.set_ylabel("ops / second")
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend()
    fig.suptitle("Throughput vs dict and sorted-list baselines (log scale, synthetic keys)")
    fig.tight_layout()
    fig.savefig(IMG / "throughput_comparison.png", dpi=150)
    plt.close(fig)

    # 2. tree shape vs n
    heights = [results["sizes"][str(s)]["bptree_stats"]["height"] for s in sizes]
    fills = [results["sizes"][str(s)]["bptree_stats"]["leaf_fill_factor"] for s in sizes]
    nodes = [results["sizes"][str(s)]["bptree_stats"]["total_nodes"] for s in sizes]
    fig, ax1 = plt.subplots(figsize=(7.5, 4.2))
    ax1.plot(sizes, heights, "o-", label="height")
    ax1.plot(sizes, [f * 10 for f in fills], "s-", label="leaf fill factor x10")
    ax1.set_xscale("log")
    ax1.set_xlabel("number of keys (log scale)")
    ax1.set_ylabel("height / fill x10")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.bar([str(s) for s in sizes], nodes, alpha=0.25, color="grey", label="total nodes")
    ax2.set_ylabel("total nodes")
    ax1.legend(loc="upper left")
    ax1.set_title("B+ tree shape vs n (order 32, random inserts)")
    fig.tight_layout()
    fig.savefig(IMG / "tree_stats_vs_n.png", dpi=150)
    plt.close(fig)

    # 3. range-scan latency vs width
    scan = results["range_scan_vs_width"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for impl in ["bptree", "sortedlist", "dict"]:
        ax.plot(scan["widths"], [t * 1e6 for t in scan[f"{impl}_s"]],
                "o-", label=impl)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("range-scan width (keys returned)")
    ax.set_ylabel("latency per scan (microseconds, log scale)")
    ax.set_title(f"Range-scan latency vs width at n={scan['n']:,}")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMG / "range_scan_latency.png", dpi=150)
    plt.close(fig)


def main() -> None:
    results = run_benchmarks()
    results["oracle_stress"] = oracle_stress()
    results["persistence"] = persistence_check()
    out = ROOT / "results" / "benchmarks.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    plots(results)
    print(json.dumps({"oracle_stress": results["oracle_stress"],
                      "persistence": results["persistence"]}, indent=2))
    print(f"wrote {out} and plots in {IMG}")


if __name__ == "__main__":
    main()
