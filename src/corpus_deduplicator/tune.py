"""Choose LSH bands and rows by minimising error areas under the S-curve."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRID_POINTS = 10_001

# Candidate generation settings shared by `dedup` and `contam`: aim for recall, because
# every candidate is verified exactly afterwards and a false positive only costs time.
RECALL_MARGIN = 0.1
RECALL_FP_WEIGHT = 0.1
RECALL_FN_WEIGHT = 0.9
RECALL_NUM_PERM = 256


def s_curve(s: np.ndarray | float, bands: int, rows: int) -> np.ndarray | float:
    """Probability that two sets with Jaccard s share a bucket in some band."""
    return 1.0 - (1.0 - np.power(s, rows)) ** bands


@dataclass(frozen=True)
class Tuning:
    bands: int
    rows: int
    threshold: float
    false_positive_area: float
    false_negative_area: float
    objective: float


def _areas(bands: int, rows: int, threshold: float) -> tuple[float, float]:
    grid = np.linspace(0.0, 1.0, GRID_POINTS)
    cut = int(round(threshold * (GRID_POINTS - 1)))
    curve = s_curve(grid, bands, rows)
    fp = float(np.trapezoid(curve[: cut + 1], grid[: cut + 1]))
    fn = float(np.trapezoid(1.0 - curve[cut:], grid[cut:]))
    return fp, fn


def tune_detail(
    threshold: float, num_perm: int, fp_weight: float = 0.5, fn_weight: float = 0.5
) -> Tuning:
    """Search every (b, r) with b*r <= num_perm for the smallest weighted error.

    objective = fp_weight * integral_0^t S(s) ds + fn_weight * integral_t^1 (1 - S(s)) ds,
    trapezoid rule on a 10,001-point grid. Ties go to fewer bands, then fewer rows.
    """
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be strictly between 0 and 1")
    if num_perm < 1:
        raise ValueError("num_perm must be positive")
    if fp_weight < 0 or fn_weight < 0:
        raise ValueError("weights must be non-negative")
    grid = np.linspace(0.0, 1.0, GRID_POINTS)
    cut = int(round(threshold * (GRID_POINTS - 1)))
    best: tuple[float, int, int] | None = None
    for rows in range(1, num_perm + 1):
        base = 1.0 - np.power(grid, rows)
        bands = np.arange(1, num_perm // rows + 1, dtype=np.float64)
        curves = 1.0 - np.power(base[None, :], bands[:, None])
        fp = np.trapezoid(curves[:, : cut + 1], grid[: cut + 1], axis=1)
        fn = np.trapezoid(1.0 - curves[:, cut:], grid[cut:], axis=1)
        objective = fp_weight * fp + fn_weight * fn
        idx = int(np.argmin(objective))
        candidate = (float(objective[idx]), idx + 1, rows)
        if best is None or candidate < best:
            best = candidate
    assert best is not None
    _, b, r = best
    fp_area, fn_area = _areas(b, r, threshold)
    return Tuning(b, r, threshold, fp_area, fn_area, fp_weight * fp_area + fn_weight * fn_area)


def tune(
    threshold: float, num_perm: int, fp_weight: float = 0.5, fn_weight: float = 0.5
) -> tuple[int, int]:
    """(bands, rows) minimising the weighted S-curve error for `threshold`."""
    t = tune_detail(threshold, num_perm, fp_weight, fn_weight)
    return t.bands, t.rows


def recall_weighted(threshold: float, num_perm: int = RECALL_NUM_PERM) -> tuple[int, int]:
    """Banding for candidate generation at a report threshold.

    The S-curve is centred `RECALL_MARGIN` below the threshold and misses are weighted
    nine times as heavily as extra candidates.
    """
    cand = max(threshold - RECALL_MARGIN, 0.05)
    return tune(cand, num_perm, RECALL_FP_WEIGHT, RECALL_FN_WEIGHT)


def curve_table(
    bands: int, rows: int, threshold: float, step: float = 0.05
) -> list[tuple[float, float]]:
    """(s, S(s)) rows for s = 0, step, ... 1."""
    n = int(round(1.0 / step))
    return [(i * step, float(s_curve(i * step, bands, rows))) for i in range(n + 1)]


def format_curve(tuning: Tuning, num_perm: int) -> str:
    """Human-readable tuning summary and S-curve table."""
    lines = [
        f"threshold {tuning.threshold:.2f}, {num_perm} permutations, "
        f"b={tuning.bands} bands x r={tuning.rows} rows ({tuning.bands * tuning.rows} used)",
        f"false-positive area {tuning.false_positive_area:.5f}, "
        f"false-negative area {tuning.false_negative_area:.5f}, "
        f"objective {tuning.objective:.5f}",
        "",
        "  jaccard  P(candidate)",
    ]
    for s, p in curve_table(tuning.bands, tuning.rows, tuning.threshold):
        marker = "  <- threshold" if abs(s - tuning.threshold) < 1e-9 else ""
        lines.append(f"  {s:7.2f}  {p:12.4f}{marker}")
    return "\n".join(lines)
