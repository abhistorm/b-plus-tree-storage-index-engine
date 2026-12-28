"""Node types for the B+ tree.

A B+ tree keeps every key/value pair in its leaves.  Internal nodes hold
only separator keys and child pointers, which keeps the tree shallow and
makes ordered scans a simple walk along the leaf linked list.
"""
from __future__ import annotations


class LeafNode:
    """Leaf holding sorted keys, parallel values, and a next-leaf pointer."""

    __slots__ = ("keys", "values", "next")

    def __init__(self, keys=None, values=None):
        self.keys = list(keys) if keys else []
        self.values = list(values) if values else []
        self.next: LeafNode | None = None

    @property
    def is_leaf(self) -> bool:
        return True

    def __len__(self) -> int:
        return len(self.keys)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"LeafNode(keys={self.keys!r})"


class InternalNode:
    """Internal node: ``len(children) == len(keys) + 1`` at all times.

    Invariant: ``keys[i]`` equals the smallest key stored in the subtree of
    ``children[i + 1]``.  The tree recomputes separators from child minima
    after every structural change, so this invariant cannot drift.
    """

    __slots__ = ("keys", "children")

    def __init__(self, keys=None, children=None):
        self.keys = list(keys) if keys else []
        self.children = list(children) if children else []

    @property
    def is_leaf(self) -> bool:
        return False

    def __len__(self) -> int:
        return len(self.keys)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"InternalNode(keys={self.keys!r}, children={len(self.children)})"
