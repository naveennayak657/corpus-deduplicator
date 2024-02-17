"""MinHash signatures from a seeded universal hash family, vectorised in NumPy."""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence

import numpy as np

PRIME = (1 << 61) - 1
_P = np.uint64(PRIME)
_M31 = np.uint64((1 << 31) - 1)
_M30 = np.uint64((1 << 30) - 1)
_S31 = np.uint64(31)
_S30 = np.uint64(30)
_S61 = np.uint64(61)
_CHUNK = 2048


def _fold(v: np.ndarray) -> np.ndarray:
    """Reduce values below 2^64 modulo 2^61 - 1 (2^61 is 1 modulo the prime)."""
    v = (v & _P) + (v >> _S61)
    return np.where(v >= _P, v - _P, v)


def mulmod(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(a * x) mod (2^61 - 1) for uint64 arrays below the prime, without overflow.

    Both operands are split into 31 and 30 bit limbs so every partial product fits in
    64 bits. With 2^61 = 1 (mod p), the limb weights 2^62 and 2^31 fold to 2 and a shift.
    """
    a0, a1 = a & _M31, a >> _S31
    x0, x1 = x & _M31, x >> _S31
    cross = a1 * x0 + a0 * x1
    total = (a1 * x1) * np.uint64(2) + (cross >> _S30) + ((cross & _M30) << _S31) + a0 * x0
    return _fold(total)


def split_hashes(shingle_set: Iterable[int]) -> np.ndarray:
    """Shingle hashes as a sorted uint64 array reduced below the prime."""
    arr = np.fromiter(shingle_set, dtype=np.uint64)
    arr.sort()
    return arr % _P


class MinHasher:
    """`num_perm` hash functions h(x) = (a*x + b) mod (2^61 - 1), seeded and reproducible."""

    def __init__(self, num_perm: int = 128, seed: int = 0) -> None:
        if num_perm < 1:
            raise ValueError("num_perm must be positive")
        # random.Random is stable across Python versions, unlike NumPy's generator streams.
        rng = random.Random(seed)
        self.num_perm = num_perm
        self.seed = seed
        self.a = np.array([rng.randrange(1, PRIME) for _ in range(num_perm)], dtype=np.uint64)
        self.b = np.array([rng.randrange(0, PRIME) for _ in range(num_perm)], dtype=np.uint64)

    def signature(self, shingle_set: Iterable[int]) -> np.ndarray:
        """Per-permutation minimum hash. An empty set maps to the all-prime sentinel."""
        x = split_hashes(shingle_set)
        sig = np.full(self.num_perm, PRIME, dtype=np.uint64)
        a = self.a[:, None]
        b = self.b[:, None]
        for start in range(0, len(x), _CHUNK):
            vals = mulmod(a, x[None, start : start + _CHUNK]) + b
            vals = np.where(vals >= _P, vals - _P, vals)
            sig = np.minimum(sig, vals.min(axis=1))
        return sig

    def signatures(self, sets: Sequence[Iterable[int]]) -> np.ndarray:
        """Signature matrix with one row per document."""
        out = np.empty((len(sets), self.num_perm), dtype=np.uint64)
        for i, s in enumerate(sets):
            out[i] = self.signature(s)
        return out


def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Fraction of agreeing permutations, an unbiased estimate of the Jaccard similarity."""
    return float(np.mean(sig_a == sig_b))
