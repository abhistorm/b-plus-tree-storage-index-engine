"""Disk persistence with integrity checking.

File format (all integers big-endian)::

    offset  size  field
    0       4     magic b"BPT1"
    4       1     format version (1)
    5       4     tree order (uint32)
    9       8     payload length in bytes (uint64)
    17      4     CRC-32 of the payload (uint32, zlib.crc32)
    21      N     payload: pickled node structure

The payload stores the actual node structure (not just the items), so a
loaded tree has exactly the shape that was saved.  Leaf ``next``
pointers are rebuilt on load.  Any truncation, bad magic, length
mismatch or CRC mismatch raises :class:`CorruptionError` instead of
silently returning wrong data.

Note: payloads use :mod:`pickle`, so only load files from trusted
sources, exactly as with any pickle-based format.
"""
from __future__ import annotations

import pickle
import struct
import zlib
from pathlib import Path
from typing import Union

from .node import InternalNode, LeafNode
from .tree import BPlusTree

MAGIC = b"BPT1"
VERSION = 1
_HEADER = struct.Struct(">4sBIQI")  # magic, version, order, length, crc32


class CorruptionError(ValueError):
    """Raised when a persisted tree file fails integrity checks."""


def _encode_node(node):
    if node.is_leaf:
        return ("L", node.keys, node.values)
    return ("I", node.keys, [_encode_node(c) for c in node.children])


def _decode_node(data, leaves):
    kind = data[0]
    if kind == "L":
        leaf = LeafNode(list(data[1]), list(data[2]))
        leaves.append(leaf)
        return leaf
    if kind == "I":
        node = InternalNode(keys=list(data[1]),
                            children=[_decode_node(c, leaves) for c in data[2]])
        return node
    raise CorruptionError(f"unknown node kind {kind!r} in payload")


def dumps(tree: BPlusTree) -> bytes:
    """Serialise ``tree`` to bytes with header + CRC-32 checksum."""
    payload = pickle.dumps(_encode_node(tree.root), protocol=4)
    header = _HEADER.pack(MAGIC, VERSION, tree.order, len(payload),
                          zlib.crc32(payload) & 0xFFFFFFFF)
    return header + payload


def loads(data: bytes) -> BPlusTree:
    """Deserialise bytes produced by :func:`dumps`, verifying integrity."""
    if len(data) < _HEADER.size:
        raise CorruptionError("file too short to contain a header")
    magic, version, order, length, crc = _HEADER.unpack(data[:_HEADER.size])
    if magic != MAGIC:
        raise CorruptionError(f"bad magic {magic!r}; not a B+ tree file")
    if version != VERSION:
        raise CorruptionError(f"unsupported format version {version}")
    payload = data[_HEADER.size:]
    if len(payload) != length:
        raise CorruptionError(
            f"payload length mismatch: header says {length}, file has {len(payload)}")
    actual = zlib.crc32(payload) & 0xFFFFFFFF
    if actual != crc:
        raise CorruptionError(
            f"CRC-32 mismatch: header {crc:#010x}, computed {actual:#010x}")
    try:
        encoded = pickle.loads(payload)
    except Exception as exc:  # corrupt pickle despite CRC (crafted file)
        raise CorruptionError(f"payload could not be decoded: {exc}") from exc

    tree = BPlusTree(order=order)
    leaves: list = []
    tree.root = _decode_node(encoded, leaves)
    for a, b in zip(leaves, leaves[1:]):
        a.next = b
    tree._size = sum(len(leaf.keys) for leaf in leaves)
    try:
        tree.validate()
    except AssertionError as exc:
        raise CorruptionError(f"loaded tree violates invariants: {exc}") from exc
    return tree


def save(tree: BPlusTree, path: Union[str, Path]) -> int:
    """Write ``tree`` to ``path``; return the number of bytes written."""
    data = dumps(tree)
    Path(path).write_bytes(data)
    return len(data)


def load(path: Union[str, Path]) -> BPlusTree:
    """Load and integrity-check a tree previously written by :func:`save`."""
    return loads(Path(path).read_bytes())
