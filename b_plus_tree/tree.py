"""A B+ tree storage index engine, implemented from scratch.

Features
--------
* Configurable order (maximum fan-out of internal nodes).
* Insert / update / get / delete with node split, borrow and merge.
* Leaf linked list enabling O(k) ordered and range scans after an
  O(log n) descent to the first leaf.
* Range scans with independent inclusive/exclusive bounds.
* Prefix scans for string keys.
* Bottom-up bulk loading from sorted (or unsorted) items.
* Structural statistics and a full invariant validator.

Only the Python standard library is used.  Keys must be mutually
comparable; values may be any object (pickleable values are required
only for disk persistence, see :mod:`b_plus_tree.persistence`).
"""
from __future__ import annotations

import bisect
import math
from typing import Any, Iterable, Iterator, Optional, Tuple

from .node import InternalNode, LeafNode

_MISSING = object()


class BPlusTree:
    """Ordered map backed by a B+ tree.

    Parameters
    ----------
    order:
        Maximum number of children of an internal node (the fan-out).
        A leaf therefore holds at most ``order - 1`` key/value pairs.
        Must be at least 3.  Larger orders give a shallower tree and
        cheaper scans at the cost of more work per node edit.
    """

    def __init__(self, order: int = 32):
        if not isinstance(order, int) or order < 3:
            raise ValueError("order must be an integer >= 3")
        self.order = order
        self.max_leaf_keys = order - 1
        self.max_internal_keys = order - 1
        self.min_leaf_keys = math.ceil(self.max_leaf_keys / 2)
        self.min_internal_keys = math.ceil(order / 2) - 1
        self.root: LeafNode | InternalNode = LeafNode()
        self._size = 0

    # ------------------------------------------------------------------
    # basic container protocol
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    def __contains__(self, key: Any) -> bool:
        return self.get(key, _MISSING) is not _MISSING

    def __getitem__(self, key: Any) -> Any:
        value = self.get(key, _MISSING)
        if value is _MISSING:
            raise KeyError(key)
        return value

    def __setitem__(self, key: Any, value: Any) -> None:
        self.insert(key, value)

    def __delitem__(self, key: Any) -> None:
        if not self.delete(key):
            raise KeyError(key)

    def __iter__(self) -> Iterator[Any]:
        return self.keys()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"BPlusTree(order={self.order}, size={self._size}, height={self.height()})"

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _min_key(node) -> Any:
        while not node.is_leaf:
            node = node.children[0]
        return node.keys[0]

    def _refresh_separators(self, node: InternalNode) -> None:
        node.keys = [self._min_key(child) for child in node.children[1:]]

    def _find_leaf(self, key: Any) -> LeafNode:
        node = self.root
        while not node.is_leaf:
            idx = bisect.bisect_right(node.keys, key)
            node = node.children[idx]
        return node

    def _leftmost_leaf(self) -> LeafNode:
        node = self.root
        while not node.is_leaf:
            node = node.children[0]
        return node

    def height(self) -> int:
        """Number of levels; a tree whose root is a leaf has height 1."""
        node, h = self.root, 1
        while not node.is_leaf:
            node = node.children[0]
            h += 1
        return h

    # ------------------------------------------------------------------
    # point operations
    # ------------------------------------------------------------------
    def get(self, key: Any, default: Any = None) -> Any:
        leaf = self._find_leaf(key)
        idx = bisect.bisect_left(leaf.keys, key)
        if idx < len(leaf.keys) and leaf.keys[idx] == key:
            return leaf.values[idx]
        return default

    def insert(self, key: Any, value: Any) -> bool:
        """Insert or update ``key``.  Returns True if the key is new."""
        split = self._insert(self.root, key, value)
        if split is not None:
            new_node = split
            root = InternalNode(children=[self.root, new_node])
            self._refresh_separators(root)
            self.root = root
        return self._last_insert_new

    # set during _insert so insert() can report new-vs-update
    _last_insert_new = True

    def _insert(self, node, key, value):
        """Insert below ``node``; return a new sibling if ``node`` split."""
        if node.is_leaf:
            idx = bisect.bisect_left(node.keys, key)
            if idx < len(node.keys) and node.keys[idx] == key:
                node.values[idx] = value
                self._last_insert_new = False
                return None
            node.keys.insert(idx, key)
            node.values.insert(idx, value)
            self._size += 1
            self._last_insert_new = True
            if len(node.keys) <= self.max_leaf_keys:
                return None
            mid = (len(node.keys) + 1) // 2
            sibling = LeafNode(node.keys[mid:], node.values[mid:])
            node.keys, node.values = node.keys[:mid], node.values[:mid]
            sibling.next = node.next
            node.next = sibling
            return sibling

        idx = bisect.bisect_right(node.keys, key)
        split = self._insert(node.children[idx], key, value)
        if split is not None:
            node.children.insert(idx + 1, split)
        self._refresh_separators(node)
        if len(node.keys) <= self.max_internal_keys:
            return None
        mid = len(node.children) // 2
        sibling = InternalNode(children=node.children[mid:])
        node.children = node.children[:mid]
        self._refresh_separators(node)
        self._refresh_separators(sibling)
        return sibling

    def update(self, items) -> None:
        """Insert/update many pairs from a mapping or iterable of pairs."""
        pairs = items.items() if hasattr(items, "items") else items
        for key, value in pairs:
            self.insert(key, value)

    def delete(self, key: Any) -> bool:
        """Remove ``key``; return True if it was present."""
        deleted = self._delete(self.root, key)
        if deleted:
            self._size -= 1
            # Root shrink: an internal root with one child collapses.
            while not self.root.is_leaf and len(self.root.children) == 1:
                self.root = self.root.children[0]
        return deleted

    def pop(self, key: Any, default: Any = _MISSING) -> Any:
        value = self.get(key, _MISSING)
        if value is _MISSING:
            if default is _MISSING:
                raise KeyError(key)
            return default
        self.delete(key)
        return value

    def clear(self) -> None:
        self.root = LeafNode()
        self._size = 0

    def _is_underfull(self, node) -> bool:
        if node.is_leaf:
            return len(node.keys) < self.min_leaf_keys
        return len(node.keys) < self.min_internal_keys

    def _delete(self, node, key) -> bool:
        if node.is_leaf:
            idx = bisect.bisect_left(node.keys, key)
            if idx < len(node.keys) and node.keys[idx] == key:
                del node.keys[idx]
                del node.values[idx]
                return True
            return False

        idx = bisect.bisect_right(node.keys, key)
        child = node.children[idx]
        deleted = self._delete(child, key)
        if not deleted:
            return False
        if self._is_underfull(child):
            self._fix_underflow(node, idx)
        if node.children:
            self._refresh_separators(node)
        return True

    def _fix_underflow(self, parent: InternalNode, idx: int) -> None:
        """Borrow from a sibling of ``parent.children[idx]`` or merge."""
        child = parent.children[idx]
        left = parent.children[idx - 1] if idx > 0 else None
        right = parent.children[idx + 1] if idx + 1 < len(parent.children) else None

        def can_spare(sib) -> bool:
            if sib is None:
                return False
            minimum = self.min_leaf_keys if sib.is_leaf else self.min_internal_keys
            return len(sib.keys) > minimum

        if can_spare(left):
            if child.is_leaf:
                child.keys.insert(0, left.keys.pop())
                child.values.insert(0, left.values.pop())
            else:
                child.children.insert(0, left.children.pop())
                self._refresh_separators(left)
                self._refresh_separators(child)
            return
        if can_spare(right):
            if child.is_leaf:
                child.keys.append(right.keys.pop(0))
                child.values.append(right.values.pop(0))
            else:
                child.children.append(right.children.pop(0))
                self._refresh_separators(right)
                self._refresh_separators(child)
            return
        # Merge with a sibling (prefer the left one).
        if left is not None:
            self._merge_into(left, child)
            del parent.children[idx]
        else:
            self._merge_into(child, right)
            del parent.children[idx + 1]

    def _merge_into(self, dst, src) -> None:
        if dst.is_leaf:
            dst.keys.extend(src.keys)
            dst.values.extend(src.values)
            dst.next = src.next
        else:
            dst.children.extend(src.children)
            self._refresh_separators(dst)

    # ------------------------------------------------------------------
    # ordered access
    # ------------------------------------------------------------------
    def items(self) -> Iterator[Tuple[Any, Any]]:
        leaf = self._leftmost_leaf()
        while leaf is not None:
            yield from zip(leaf.keys, leaf.values)
            leaf = leaf.next

    def keys(self) -> Iterator[Any]:
        for key, _ in self.items():
            yield key

    def values(self) -> Iterator[Any]:
        for _, value in self.items():
            yield value

    def min_key(self) -> Any:
        if not self._size:
            raise ValueError("min_key() on empty tree")
        return self._leftmost_leaf().keys[0]

    def max_key(self) -> Any:
        if not self._size:
            raise ValueError("max_key() on empty tree")
        leaf = self._leftmost_leaf()
        while leaf.next is not None:
            leaf = leaf.next
        return leaf.keys[-1]

    def range_scan(
        self,
        start: Any = None,
        end: Any = None,
        *,
        include_start: bool = True,
        include_end: bool = True,
        reverse: bool = False,
    ) -> Iterator[Tuple[Any, Any]]:
        """Yield ``(key, value)`` pairs with ``start <= key <= end``.

        ``None`` bounds are open-ended.  Bounds may independently be
        made exclusive.  ``reverse=True`` materialises the (bounded)
        result and yields it in descending key order.
        """
        if reverse:
            yield from reversed(
                list(self.range_scan(start, end, include_start=include_start,
                                     include_end=include_end))
            )
            return
        if start is None:
            leaf = self._leftmost_leaf()
            idx = 0
        else:
            leaf = self._find_leaf(start)
            idx = (bisect.bisect_left(leaf.keys, start) if include_start
                   else bisect.bisect_right(leaf.keys, start))
        while leaf is not None:
            while idx < len(leaf.keys):
                key = leaf.keys[idx]
                if end is not None and (key > end or (key == end and not include_end)):
                    return
                yield key, leaf.values[idx]
                idx += 1
            leaf = leaf.next
            idx = 0

    def prefix_scan(self, prefix: str) -> Iterator[Tuple[str, Any]]:
        """Yield pairs whose string key starts with ``prefix``, in order."""
        if not isinstance(prefix, str):
            raise TypeError("prefix must be a string")
        leaf = self._find_leaf(prefix)
        idx = bisect.bisect_left(leaf.keys, prefix)
        while leaf is not None:
            while idx < len(leaf.keys):
                key = leaf.keys[idx]
                if not isinstance(key, str):
                    raise TypeError("prefix_scan requires string keys")
                if key.startswith(prefix):
                    yield key, leaf.values[idx]
                elif key > prefix:
                    return  # prefix matches form one contiguous block
                idx += 1
            leaf = leaf.next
            idx = 0

    # ------------------------------------------------------------------
    # bulk loading
    # ------------------------------------------------------------------
    @classmethod
    def bulk_load(cls, items: Iterable[Tuple[Any, Any]], order: int = 32,
                  presorted: bool = False) -> "BPlusTree":
        """Build a tree bottom-up in O(n) from ``items``.

        Duplicate keys keep the last value, matching dict semantics.
        Leaves and internal nodes are filled as evenly as possible, so
        the resulting tree is balanced with a high fill factor.
        """
        pairs = list(items)
        if not presorted:
            pairs.sort(key=lambda kv: kv[0])
        deduped: list = []
        for key, value in pairs:
            if deduped and deduped[-1][0] == key:
                deduped[-1] = (key, value)
            else:
                deduped.append((key, value))

        tree = cls(order=order)
        tree._size = len(deduped)
        if not deduped:
            return tree

        def balanced_chunks(seq, capacity):
            groups = math.ceil(len(seq) / capacity)
            base, extra = divmod(len(seq), groups)
            chunks, pos = [], 0
            for g in range(groups):
                take = base + (1 if g < extra else 0)
                chunks.append(seq[pos:pos + take])
                pos += take
            return chunks

        leaves = [LeafNode([k for k, _ in c], [v for _, v in c])
                  for c in balanced_chunks(deduped, tree.max_leaf_keys)]
        for a, b in zip(leaves, leaves[1:]):
            a.next = b
        level = leaves
        while len(level) > 1:
            parents = []
            for chunk in balanced_chunks(level, order):
                node = InternalNode(children=list(chunk))
                tree._refresh_separators(node)
                parents.append(node)
            level = parents
        tree.root = level[0]
        return tree

    # ------------------------------------------------------------------
    # statistics and validation
    # ------------------------------------------------------------------
    def stats(self) -> dict:
        """Structural statistics: height, node counts, fill factor, ..."""
        leaf_count = internal_count = 0
        leaf_keys = internal_keys = 0
        min_leaf = max_leaf = None
        stack = [self.root]
        while stack:
            node = stack.pop()
            if node.is_leaf:
                leaf_count += 1
                leaf_keys += len(node.keys)
                min_leaf = len(node.keys) if min_leaf is None else min(min_leaf, len(node.keys))
                max_leaf = len(node.keys) if max_leaf is None else max(max_leaf, len(node.keys))
            else:
                internal_count += 1
                internal_keys += len(node.keys)
                stack.extend(node.children)
        capacity = leaf_count * self.max_leaf_keys
        return {
            "size": self._size,
            "order": self.order,
            "height": self.height(),
            "leaf_nodes": leaf_count,
            "internal_nodes": internal_count,
            "total_nodes": leaf_count + internal_count,
            "leaf_fill_factor": (leaf_keys / capacity) if capacity else 0.0,
            "avg_keys_per_leaf": (leaf_keys / leaf_count) if leaf_count else 0.0,
            "min_keys_per_leaf": min_leaf or 0,
            "max_keys_per_leaf": max_leaf or 0,
            "internal_keys": internal_keys,
        }

    def validate(self) -> bool:
        """Check every structural invariant; raise AssertionError if broken."""
        leaf_depths = []

        def walk(node, depth, is_root):
            assert node.keys == sorted(node.keys), "keys not sorted in node"
            assert len(set(node.keys)) == len(node.keys), "duplicate keys in node"
            if node.is_leaf:
                assert len(node.keys) == len(node.values)
                if not is_root:
                    assert self.min_leaf_keys <= len(node.keys) <= self.max_leaf_keys, \
                        f"leaf occupancy {len(node.keys)} out of range"
                leaf_depths.append(depth)
                return list(node.keys)
            assert len(node.children) == len(node.keys) + 1
            if not is_root:
                assert self.min_internal_keys <= len(node.keys) <= self.max_internal_keys, \
                    f"internal occupancy {len(node.keys)} out of range"
            all_keys = []
            for i, child in enumerate(node.children):
                child_keys = walk(child, depth + 1, False)
                if i > 0:
                    assert node.keys[i - 1] == child_keys[0], "separator mismatch"
                all_keys.extend(child_keys)
            assert all_keys == sorted(all_keys), "subtree keys out of order"
            return all_keys

        keys = walk(self.root, 0, True)
        assert len(set(leaf_depths)) <= 1, "leaves at differing depths"
        assert len(keys) == self._size, "size counter mismatch"
        chained = [k for k, _ in self.items()]
        assert chained == keys, "leaf linked list does not match tree contents"
        return True
