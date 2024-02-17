"""Banded LSH index over MinHash signatures, with exact verification."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np

from .shingle import jaccard


class LSHIndex:
    """One dict per band, keyed by the bytes of that band's rows."""

    def __init__(self, bands: int, rows: int) -> None:
        if bands < 1 or rows < 1:
            raise ValueError("bands and rows must be positive")
        self.bands = bands
        self.rows = rows
        self._tables: list[dict[bytes, list[int]]] = [{} for _ in range(bands)]
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def _keys(self, signature: np.ndarray) -> list[bytes]:
        if len(signature) < self.bands * self.rows:
            raise ValueError("signature is shorter than bands * rows")
        return [signature[i * self.rows : (i + 1) * self.rows].tobytes() for i in range(self.bands)]

    def add(self, doc: int, signature: np.ndarray) -> None:
        for table, key in zip(self._tables, self._keys(signature), strict=True):
            table.setdefault(key, []).append(doc)
        self._size += 1

    def query(self, signature: np.ndarray) -> set[int]:
        """Documents sharing at least one band bucket with `signature`."""
        found: set[int] = set()
        for table, key in zip(self._tables, self._keys(signature), strict=True):
            found.update(table.get(key, ()))
        return found

    def candidate_pairs(self) -> list[tuple[int, int]]:
        """Sorted (i, j), i < j, for every pair that collides in some band."""
        pairs: set[tuple[int, int]] = set()
        for table in self._tables:
            for bucket in table.values():
                if len(bucket) > 1:
                    pairs.update(combinations(sorted(bucket), 2))
        return sorted(pairs)


def build_index(signatures: np.ndarray, bands: int, rows: int) -> LSHIndex:
    index = LSHIndex(bands, rows)
    for doc, sig in enumerate(signatures):
        index.add(doc, sig)
    return index


def verify_pairs(
    pairs: Sequence[tuple[int, int]],
    shingle_sets: Sequence[frozenset[int]],
    threshold: float,
) -> list[tuple[int, int, float]]:
    """Keep candidate pairs whose exact Jaccard similarity reaches `threshold`."""
    out = []
    for i, j in pairs:
        sim = jaccard(shingle_sets[i], shingle_sets[j])
        if sim >= threshold:
            out.append((i, j, sim))
    return out
