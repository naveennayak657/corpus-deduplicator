"""Empirical candidate rate versus the analytical S-curve, per Jaccard bin."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .lsh import build_index
from .minhash import MinHasher
from .oracle import all_pairs
from .tune import s_curve

MIN_PAIRS = 50
TOLERANCE = 0.05


@dataclass(frozen=True)
class AuditRow:
    low: float
    high: float
    pairs: int
    empirical: float
    analytical: float

    @property
    def gap(self) -> float:
        return abs(self.empirical - self.analytical)

    @property
    def tested(self) -> bool:
        return self.pairs >= MIN_PAIRS


def run_audit(
    shingle_sets: Sequence[frozenset[int]],
    bands: int,
    rows: int,
    num_perm: int,
    seeds: int = 20,
    bin_width: float = 0.1,
) -> list[AuditRow]:
    """Share of pairs per exact-Jaccard bin that become LSH candidates, over `seeds` seeds.

    The empirical rate is the mean over seeds. The analytical value is the mean of
    S(J) over the same pairs, using each pair's exact Jaccard similarity.
    """
    if bands * rows > num_perm:
        raise ValueError("bands * rows exceeds num_perm")
    n = len(shingle_sets)
    ii, jj, jac = all_pairs(shingle_sets)
    keys = ii * n + jj  # sorted, because all_pairs is row-major
    n_bins = int(round(1.0 / bin_width))
    bin_of = np.minimum((jac / bin_width + 1e-9).astype(np.int64), n_bins - 1)
    hits = np.zeros(len(jac), dtype=np.float64)
    for seed in range(seeds):
        sigs = MinHasher(num_perm, seed).signatures(shingle_sets)
        cand = build_index(sigs, bands, rows).candidate_pairs()
        if cand:
            cand_keys = np.fromiter((i * n + j for i, j in cand), dtype=np.int64, count=len(cand))
            hits[np.searchsorted(keys, cand_keys)] += 1.0
    curve = np.asarray(s_curve(jac, bands, rows))
    out = []
    for b in range(n_bins):
        mask = bin_of == b
        count = int(mask.sum())
        if count == 0:
            continue
        out.append(
            AuditRow(
                b * bin_width,
                (b + 1) * bin_width,
                count,
                float(hits[mask].sum() / (count * seeds)),
                float(curve[mask].mean()),
            )
        )
    return out


def format_audit(rows: Sequence[AuditRow], bands: int, rn: int, num_perm: int, seeds: int) -> str:
    lines = [
        f"b={bands} bands x r={rn} rows, {num_perm} permutations, {seeds} hash seeds",
        f"bins with at least {MIN_PAIRS} pairs are checked against a {TOLERANCE:.2f} tolerance",
        "",
        "  jaccard bin     pairs  empirical  analytical    gap  checked",
    ]
    for r in rows:
        status = ("ok" if r.gap <= TOLERANCE else "FAIL") if r.tested else "-"
        lines.append(
            f"  {r.low:.1f} - {r.high:.1f}  {r.pairs:8d}  {r.empirical:9.4f}  "
            f"{r.analytical:10.4f}  {r.gap:5.3f}  {status}"
        )
    return "\n".join(lines)
