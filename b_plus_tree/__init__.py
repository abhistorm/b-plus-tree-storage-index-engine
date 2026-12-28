"""B+ tree storage index engine, from scratch (stdlib only)."""
from .node import InternalNode, LeafNode
from .persistence import CorruptionError, load, loads, save, dumps
from .tree import BPlusTree

__version__ = "1.0.0"
__all__ = [
    "BPlusTree", "LeafNode", "InternalNode",
    "CorruptionError", "save", "load", "dumps", "loads",
]
