import numpy as np
import pytest
from scipy import stats

from redteam.checks.power import (
    check_power,
    compare_means,
    outlier_sensitivity,
    required_n_per_group,
)

RNG = np.random.default_rng(0)


# ---------- compare_means ----------

def test_matches_scipy_welch_test():
    a, b = RNG.normal(100, 15, 80), RNG.normal(108, 25, 60)
    r = compare_means(a, b)
    assert r.p_value == pytest.approx(stats.ttest_ind(b, a, equal_var=False).pvalue)
    assert r.diff == pytest.approx(b.mean() - a.mean())
    assert r.ci_low < r.diff < r.ci_high


def test_large_clear_effect_excludes_zero():
    r = compare_means(RNG.normal(100, 10, 2000), RNG.normal(110, 10, 2000))
    assert not r.ci_includes_zero
    assert r.rel_lift == pytest.approx(0.10, abs=0.02)


def test_no_effect_small_sample_includes_zero():
    r = compare_means([10, 12, 9, 11, 10], [11, 9, 10, 12, 10])
    assert r.ci_includes_zero


def test_compare_means_rejects_bad_input():
    with pytest.raises(ValueError):
        compare_means([1], [1, 2])
    with pytest.raises(ValueError):
        compare_means([1, float("nan")], [1, 2])
    with pytest.raises(ValueError):
        compare_means([5, 5, 5], [5, 5, 5])


# ---------- power ----------

def test_required_n_textbook_value():
    # Cohen's d = 0.5, alpha 0.05, power 0.8 -> 63.77 -> 64 per group
    assert required_n_per_group(sd=10, min_effect=5) == 64


def test_smaller_effects_need_more_data():
    assert required_n_per_group(10, 2) > required_n_per_group(10, 5)


def test_check_power_flags_small_groups():
    base, comp = RNG.normal(400, 200, 2000), RNG.normal(400, 200, 50)
    p = check_power(base, comp, min_effect=40)  # 10% of 400
    assert p.underpowered
    assert p.n_smallest_group == 50
    assert p.n_required_per_group > 300


def test_check_power_ok_when_big_enough():
    base, comp = RNG.normal(400, 200, 2000), RNG.normal(400, 200, 2000)
    assert not check_power(base, comp, min_effect=40).underpowered


# ---------- outlier_sensitivity ----------

def test_single_huge_value_is_fragile():
    base = RNG.normal(400, 50, 1000)
    comp = np.append(RNG.normal(400, 50, 99), 20_000)  # one catering order
    r = outlier_sensitivity(base, comp)
    assert r.full.rel_lift > 0.3
    assert r.fragile
    assert r.n_dropped_comparison == 1


def test_genuine_shift_is_not_fragile():
    r = outlier_sensitivity(RNG.normal(400, 50, 1000), RNG.normal(450, 50, 1000))
    assert not r.fragile


def test_outlier_rejects_bad_share():
    with pytest.raises(ValueError):
        outlier_sensitivity([1, 2, 3], [1, 2, 3], drop_top_share=0.6)
