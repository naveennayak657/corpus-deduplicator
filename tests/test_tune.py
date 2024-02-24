import numpy as np
import pytest

from corpus_deduplicator.tune import (
    curve_table,
    format_curve,
    recall_weighted,
    s_curve,
    tune,
    tune_detail,
)


def brute_force(threshold, num_perm, fp_weight, fn_weight):
    """Independent minimiser: explicit trapezoid sums over every (b, r)."""
    xs = np.arange(10_001) / 10_000
    cut = round(threshold * 10_000)
    best = None
    for r in range(1, num_perm + 1):
        for b in range(1, num_perm // r + 1):
            y = 1 - (1 - xs**r) ** b
            fp = float(np.sum((y[:cut] + y[1 : cut + 1]) / 2) * 1e-4)
            fn = float(np.sum(((1 - y[cut:-1]) + (1 - y[cut + 1 :])) / 2) * 1e-4)
            cost = fp_weight * fp + fn_weight * fn
            if best is None or cost < best[0] - 1e-15:
                best = (cost, b, r)
    return best[1], best[2]


@pytest.mark.parametrize(
    ("threshold", "perms", "fp", "fn", "expected"),
    [
        (0.7, 128, 0.5, 0.5, (14, 9)),
        (0.8, 128, 0.5, 0.5, (9, 13)),
        (0.5, 256, 0.5, 0.5, (42, 6)),
        (0.7, 128, 0.1, 0.9, (20, 6)),
    ],
)
def test_tuned_bands_match_brute_force(threshold, perms, fp, fn, expected):
    assert tune(threshold, perms, fp, fn) == expected
    assert brute_force(threshold, perms, fp, fn) == expected


def test_recall_weighted_setting_used_by_contamination():
    assert recall_weighted(0.7) == (42, 6)
    assert tune(0.6, 256, 0.1, 0.9) == (42, 6)


def test_s_curve_hand_values():
    assert s_curve(0.0, 14, 9) == 0.0
    assert s_curve(1.0, 14, 9) == 1.0
    assert s_curve(0.5, 1, 2) == 0.25
    assert s_curve(0.5, 2, 1) == 0.75
    assert abs(float(s_curve(0.7, 14, 9)) - (1 - (1 - 0.7**9) ** 14)) < 1e-15


def test_rows_and_bands_never_exceed_the_permutation_budget():
    for threshold, perms in [(0.3, 20), (0.9, 50), (0.5, 7)]:
        b, r = tune(threshold, perms)
        assert b * r <= perms


def test_error_areas_are_reported():
    t = tune_detail(0.7, 128)
    assert (t.bands, t.rows) == (14, 9)
    assert abs(t.objective - (0.5 * t.false_positive_area + 0.5 * t.false_negative_area)) < 1e-12
    assert 0.0346 < t.false_positive_area < 0.0347


def test_heavier_miss_weight_gives_a_more_permissive_curve():
    strict = tune(0.7, 128, 0.9, 0.1)
    lenient = tune(0.7, 128, 0.1, 0.9)
    assert s_curve(0.5, *lenient) > s_curve(0.5, *strict)


def test_curve_table_and_format():
    rows = curve_table(14, 9, 0.7)
    assert rows[0] == (0.0, 0.0) and rows[-1][1] == 1.0 and len(rows) == 21
    text = format_curve(tune_detail(0.7, 128), 128)
    assert "b=14 bands x r=9 rows" in text
    assert "<- threshold" in text


@pytest.mark.parametrize("threshold", [0.0, 1.0, -0.2])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        tune(threshold, 128)
