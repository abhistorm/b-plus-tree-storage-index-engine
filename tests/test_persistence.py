import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from b_plus_tree import BPlusTree, CorruptionError, dumps, load, loads, save


def make(n=1000, order=16):
    keys = list(range(n))
    random.Random(5).shuffle(keys)
    t = BPlusTree(order=order)
    for k in keys:
        t.insert(k, f"value-{k}")
    return t


class TestPersistence(unittest.TestCase):
    def test_round_trip_bytes(self):
        t = make()
        loaded = loads(dumps(t))
        self.assertEqual(dict(loaded.items()), dict(t.items()))
        self.assertEqual(loaded.order, t.order)
        loaded.validate()

    def test_round_trip_file(self):
        t = make(500, order=8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tree.bpt"
            written = save(t, path)
            self.assertEqual(written, path.stat().st_size)
            loaded = load(path)
        self.assertEqual(dict(loaded.items()), dict(t.items()))

    def test_round_trip_empty(self):
        loaded = loads(dumps(BPlusTree(order=8)))
        self.assertEqual(len(loaded), 0)
        loaded.validate()

    def test_round_trip_string_keys_and_shape(self):
        t = BPlusTree(order=4)
        for i in range(300):
            t.insert(f"k{i:04d}", i)
        loaded = loads(dumps(t))
        self.assertEqual(loaded.stats(), t.stats())
        self.assertEqual([k for k, _ in loaded.prefix_scan("k01")],
                         [k for k, _ in t.prefix_scan("k01")])

    def test_loaded_tree_still_mutable(self):
        loaded = loads(dumps(make(200, order=8)))
        for k in range(0, 200, 2):
            loaded.delete(k)
        loaded.insert(10_000, "new")
        loaded.validate()
        self.assertEqual(loaded[10_000], "new")

    def test_corrupt_payload_byte_detected(self):
        data = bytearray(dumps(make(200)))
        data[-5] ^= 0xFF
        with self.assertRaises(CorruptionError):
            loads(bytes(data))

    def test_corrupt_header_crc_detected(self):
        data = bytearray(dumps(make(200)))
        data[17] ^= 0xFF
        with self.assertRaises(CorruptionError):
            loads(bytes(data))

    def test_truncated_file_detected(self):
        data = dumps(make(200))
        with self.assertRaises(CorruptionError):
            loads(data[: len(data) // 2])

    def test_bad_magic_detected(self):
        data = bytearray(dumps(make(10)))
        data[0:4] = b"NOPE"
        with self.assertRaises(CorruptionError):
            loads(bytes(data))

    def test_too_short_detected(self):
        with self.assertRaises(CorruptionError):
            loads(b"BPT")

    def test_appended_garbage_detected(self):
        with self.assertRaises(CorruptionError):
            loads(dumps(make(10)) + b"garbage")


if __name__ == "__main__":
    unittest.main()
