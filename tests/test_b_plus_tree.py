import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b_plus_tree import BPlusTree


def make(n=200, order=8, shuffle=True, seed=1):
    keys = list(range(n))
    if shuffle:
        random.Random(seed).shuffle(keys)
    tree = BPlusTree(order=order)
    for k in keys:
        tree.insert(k, k * 10)
    return tree


class TestBasics(unittest.TestCase):
    def test_empty_len(self):
        self.assertEqual(len(BPlusTree()), 0)

    def test_empty_bool(self):
        self.assertFalse(BPlusTree())

    def test_empty_get_default(self):
        self.assertIsNone(BPlusTree().get(5))
        self.assertEqual(BPlusTree().get(5, "x"), "x")

    def test_invalid_order_too_small(self):
        with self.assertRaises(ValueError):
            BPlusTree(order=2)

    def test_invalid_order_type(self):
        with self.assertRaises(ValueError):
            BPlusTree(order=3.5)

    def test_single_insert_get(self):
        t = BPlusTree()
        self.assertTrue(t.insert(1, "a"))
        self.assertEqual(t[1], "a")

    def test_insert_update_returns_false_and_replaces(self):
        t = BPlusTree()
        t.insert(1, "a")
        self.assertFalse(t.insert(1, "b"))
        self.assertEqual(t[1], "b")
        self.assertEqual(len(t), 1)

    def test_getitem_missing_raises(self):
        with self.assertRaises(KeyError):
            BPlusTree()[99]

    def test_contains(self):
        t = make(50)
        self.assertIn(25, t)
        self.assertNotIn(999, t)

    def test_setitem_delitem(self):
        t = BPlusTree(order=4)
        for i in range(30):
            t[i] = i
        del t[15]
        self.assertNotIn(15, t)
        self.assertEqual(len(t), 29)
        t.validate()

    def test_delitem_missing_raises(self):
        with self.assertRaises(KeyError):
            del make(10)[12345]

    def test_delete_missing_returns_false(self):
        self.assertFalse(make(10).delete(12345))

    def test_pop(self):
        t = make(20)
        self.assertEqual(t.pop(5), 50)
        self.assertNotIn(5, t)

    def test_pop_default_and_raise(self):
        t = make(20)
        self.assertEqual(t.pop(999, "d"), "d")
        with self.assertRaises(KeyError):
            t.pop(999)

    def test_clear(self):
        t = make(100)
        t.clear()
        self.assertEqual(len(t), 0)
        self.assertEqual(list(t.items()), [])
        t.validate()

    def test_update_dict_and_pairs(self):
        t = BPlusTree(order=4)
        t.update({1: "a", 2: "b"})
        t.update([(3, "c"), (1, "z")])
        self.assertEqual(dict(t.items()), {1: "z", 2: "b", 3: "c"})

    def test_min_max_key(self):
        t = make(100)
        self.assertEqual(t.min_key(), 0)
        self.assertEqual(t.max_key(), 99)

    def test_min_max_empty_raises(self):
        with self.assertRaises(ValueError):
            BPlusTree().min_key()
        with self.assertRaises(ValueError):
            BPlusTree().max_key()


class TestOrdering(unittest.TestCase):
    def test_items_sorted_after_random_insert(self):
        t = make(500, order=8)
        self.assertEqual([k for k, _ in t.items()], list(range(500)))

    def test_keys_values_iterators(self):
        t = make(50)
        self.assertEqual(list(t.keys()), list(range(50)))
        self.assertEqual(list(t.values()), [k * 10 for k in range(50)])
        self.assertEqual(list(t), list(range(50)))

    def test_string_keys(self):
        t = BPlusTree(order=4)
        for w in ["pear", "apple", "kiwi", "banana", "fig"]:
            t.insert(w, len(w))
        self.assertEqual(list(t.keys()), ["apple", "banana", "fig", "kiwi", "pear"])

    def test_tuple_keys(self):
        t = BPlusTree(order=4)
        for i in range(50):
            t.insert((i % 5, i), i)
        keys = list(t.keys())
        self.assertEqual(keys, sorted(keys))

    def test_sequential_insert(self):
        t = make(1000, order=16, shuffle=False)
        t.validate()
        self.assertEqual(len(t), 1000)

    def test_reverse_insert(self):
        t = BPlusTree(order=16)
        for k in range(999, -1, -1):
            t.insert(k, k)
        t.validate()
        self.assertEqual(list(t.keys()), list(range(1000)))

    def test_various_orders(self):
        for order in (3, 4, 5, 7, 16, 32, 128):
            t = make(400, order=order)
            t.validate()
            self.assertEqual(len(t), 400)


class TestDelete(unittest.TestCase):
    def test_delete_all_random_order(self):
        t = make(500, order=8)
        keys = list(range(500))
        random.Random(3).shuffle(keys)
        for k in keys:
            self.assertTrue(t.delete(k))
        self.assertEqual(len(t), 0)
        t.validate()

    def test_delete_all_sequential(self):
        t = make(500, order=8, shuffle=False)
        for k in range(500):
            self.assertTrue(t.delete(k))
            if k % 50 == 0:
                t.validate()
        self.assertEqual(len(t), 0)

    def test_delete_all_reverse(self):
        t = make(500, order=8, shuffle=False)
        for k in range(499, -1, -1):
            self.assertTrue(t.delete(k))
        t.validate()
        self.assertEqual(len(t), 0)

    def test_delete_every_other_then_reinsert(self):
        t = make(400, order=8)
        for k in range(0, 400, 2):
            t.delete(k)
        t.validate()
        self.assertEqual(list(t.keys()), list(range(1, 400, 2)))
        for k in range(0, 400, 2):
            t.insert(k, -k)
        t.validate()
        self.assertEqual(len(t), 400)
        self.assertEqual(t[10], -10)

    def test_root_shrinks(self):
        t = make(200, order=8)
        self.assertGreater(t.height(), 2)
        for k in range(195):
            t.delete(k)
        self.assertLessEqual(t.height(), 2)
        t.validate()


class TestRangeAndPrefix(unittest.TestCase):
    def setUp(self):
        self.t = make(100, order=8, shuffle=False)

    def test_range_inclusive(self):
        self.assertEqual([k for k, _ in self.t.range_scan(10, 15)],
                         [10, 11, 12, 13, 14, 15])

    def test_range_exclusive_both(self):
        self.assertEqual(
            [k for k, _ in self.t.range_scan(10, 15, include_start=False,
                                             include_end=False)],
            [11, 12, 13, 14])

    def test_range_exclusive_start_only(self):
        self.assertEqual(
            [k for k, _ in self.t.range_scan(10, 12, include_start=False)],
            [11, 12])

    def test_range_exclusive_end_only(self):
        self.assertEqual(
            [k for k, _ in self.t.range_scan(10, 12, include_end=False)],
            [10, 11])

    def test_range_open_start(self):
        self.assertEqual([k for k, _ in self.t.range_scan(None, 3)], [0, 1, 2, 3])

    def test_range_open_end(self):
        self.assertEqual([k for k, _ in self.t.range_scan(97, None)], [97, 98, 99])

    def test_range_full(self):
        self.assertEqual(len(list(self.t.range_scan())), 100)

    def test_range_empty_and_inverted(self):
        self.assertEqual(list(self.t.range_scan(50, 40)), [])
        self.assertEqual(list(self.t.range_scan(200, 300)), [])

    def test_range_non_present_bounds(self):
        t = BPlusTree(order=4)
        for k in range(0, 100, 10):
            t.insert(k, k)
        self.assertEqual([k for k, _ in t.range_scan(15, 45)], [20, 30, 40])

    def test_range_reverse(self):
        self.assertEqual([k for k, _ in self.t.range_scan(10, 14, reverse=True)],
                         [14, 13, 12, 11, 10])

    def test_prefix_scan(self):
        t = BPlusTree(order=4)
        for w in ["app", "apple", "apricot", "banana", "band", "cherry"]:
            t.insert(w, w.upper())
        self.assertEqual([k for k, _ in t.prefix_scan("ap")],
                         ["app", "apple", "apricot"])
        self.assertEqual([k for k, _ in t.prefix_scan("ban")], ["banana", "band"])

    def test_prefix_scan_no_match_and_empty(self):
        t = BPlusTree(order=4)
        for w in ["apple", "banana"]:
            t.insert(w, 1)
        self.assertEqual(list(t.prefix_scan("z")), [])
        self.assertEqual(len(list(t.prefix_scan(""))), 2)

    def test_prefix_scan_type_errors(self):
        t = make(10)
        with self.assertRaises(TypeError):
            list(t.prefix_scan(5))
        with self.assertRaises(TypeError):
            list(t.prefix_scan("a"))


class TestBulkLoad(unittest.TestCase):
    def test_bulk_load_sorted(self):
        t = BPlusTree.bulk_load([(k, k * 2) for k in range(1000)], order=16,
                                presorted=True)
        t.validate()
        self.assertEqual(len(t), 1000)
        self.assertEqual(t[999], 1998)

    def test_bulk_load_unsorted(self):
        items = [(k, k) for k in range(500)]
        random.Random(2).shuffle(items)
        t = BPlusTree.bulk_load(items, order=8)
        t.validate()
        self.assertEqual(list(t.keys()), list(range(500)))

    def test_bulk_load_duplicates_last_wins(self):
        t = BPlusTree.bulk_load([(1, "a"), (2, "b"), (1, "z")], order=4)
        self.assertEqual(dict(t.items()), {1: "z", 2: "b"})

    def test_bulk_load_empty_and_single(self):
        self.assertEqual(len(BPlusTree.bulk_load([])), 0)
        t = BPlusTree.bulk_load([(7, "x")])
        self.assertEqual(t[7], "x")
        t.validate()

    def test_bulk_load_high_fill(self):
        t = BPlusTree.bulk_load([(k, k) for k in range(10_000)], order=32,
                                presorted=True)
        self.assertGreater(t.stats()["leaf_fill_factor"], 0.95)

    def test_bulk_then_insert_delete(self):
        t = BPlusTree.bulk_load([(k, k) for k in range(0, 1000, 2)], order=8,
                                presorted=True)
        for k in range(1, 1000, 2):
            t.insert(k, k)
        for k in range(0, 1000, 3):
            t.delete(k)
        t.validate()
        self.assertEqual(list(t.keys()), [k for k in range(1000) if k % 3 != 0])


class TestStatsAndOracle(unittest.TestCase):
    def test_stats_fields(self):
        s = make(1000, order=16).stats()
        for field in ("size", "order", "height", "leaf_nodes", "internal_nodes",
                      "total_nodes", "leaf_fill_factor", "avg_keys_per_leaf"):
            self.assertIn(field, s)
        self.assertEqual(s["size"], 1000)
        self.assertGreater(s["leaf_fill_factor"], 0.4)
        self.assertLessEqual(s["leaf_fill_factor"], 1.0)

    def test_height_grows_logarithmically(self):
        small = BPlusTree.bulk_load([(k, k) for k in range(100)], order=32,
                                    presorted=True)
        big = BPlusTree.bulk_load([(k, k) for k in range(100_000)], order=32,
                                  presorted=True)
        self.assertLessEqual(big.height() - small.height(), 2)

    def test_oracle_random_ops_small_order(self):
        self._oracle(order=4, ops=20_000, keyspace=800, seed=11)

    def test_oracle_random_ops_medium_order(self):
        self._oracle(order=16, ops=30_000, keyspace=5_000, seed=12)

    def test_oracle_random_ops_large_order(self):
        self._oracle(order=64, ops=20_000, keyspace=10_000, seed=13)

    def test_oracle_string_keys(self):
        rng = random.Random(14)
        tree, oracle = BPlusTree(order=8), {}
        words = [f"key-{i:04d}" for i in range(600)]
        for step in range(8_000):
            w = rng.choice(words)
            if rng.random() < 0.55:
                tree.insert(w, step)
                oracle[w] = step
            else:
                self.assertEqual(tree.delete(w), w in oracle)
                oracle.pop(w, None)
        self.assertEqual(dict(tree.items()), oracle)
        tree.validate()

    def _oracle(self, order, ops, keyspace, seed):
        rng = random.Random(seed)
        tree, oracle = BPlusTree(order=order), {}
        for step in range(ops):
            key = rng.randrange(keyspace)
            roll = rng.random()
            if roll < 0.45:
                self.assertEqual(tree.insert(key, step), key not in oracle)
                oracle[key] = step
            elif roll < 0.75:
                self.assertEqual(tree.delete(key), key in oracle)
                oracle.pop(key, None)
            elif roll < 0.9:
                self.assertEqual(tree.get(key), oracle.get(key))
            else:
                lo = rng.randrange(keyspace)
                hi = lo + rng.randrange(200)
                expected = sorted((k, v) for k, v in oracle.items() if lo <= k <= hi)
                self.assertEqual(list(tree.range_scan(lo, hi)), expected)
            if step % 2_000 == 0:
                self.assertEqual(dict(tree.items()), oracle)
                tree.validate()
        self.assertEqual(dict(tree.items()), oracle)
        self.assertEqual(len(tree), len(oracle))
        tree.validate()


if __name__ == "__main__":
    unittest.main()
