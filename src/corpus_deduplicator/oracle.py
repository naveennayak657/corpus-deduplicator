"""Exact all-pairs Jaccard for small samples; the reference the LSH path is checked against."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

MAX_DOCS = 1_000


def all_pairs(
    shingle_sets: Sequence[frozenset[int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Arrays (i, j, jaccard) for every pair i < j, in row-major order."""
    n = len(shingle_sets)
    if n > MAX_DOCS:
        raise ValueError(f"the oracle is quadratic; refusing {n} documents (max {MAX_DOCS})")
    sizes = [len(s) for s in shingle_sets]
    ii: list[int] = []
    jj: list[int] = []
    jac: list[float] = []
    for i in range(n):
        a = shingle_sets[i]
        for j in range(i + 1, n):
            b = shingle_sets[j]
            if not a and not b:
                sim = 1.0
            else:
                inter = len(a & b) if a and b else 0
                sim = inter / (sizes[i] + sizes[j] - inter)
            ii.append(i)
            jj.append(j)
            jac.append(sim)
    return (
        np.asarray(ii, dtype=np.int64),
        np.asarray(jj, dtype=np.int64),
        np.asarray(jac, dtype=np.float64),
    )


def pairs_above(shingle_sets: Sequence[frozenset[int]], threshold: float) -> set[tuple[int, int]]:
    """All pairs whose exact Jaccard similarity is at least `threshold`."""
    ii, jj, jac = all_pairs(shingle_sets)
    keep = jac >= threshold
    return set(zip(ii[keep].tolist(), jj[keep].tolist(), strict=True))
