import numpy as np
import pandas as pd
import pytest

from redteam.checks.seasonality import same_weekday_lift

WEEKLY = np.array([100, 98, 100, 102, 120, 138, 127])  # Mon..Sun


def series(weeks=12, noise=3.0, seed=0, boost=None):
    """Daily counts with a weekly cycle; `boost` = {date: multiplier}."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-01-06", periods=7 * weeks, freq="D")  # starts on a Monday
    values = WEEKLY[days.day_of_week] + rng.normal(0, noise, len(days))
    s = pd.Series(values, index=days)
    for d, m in (boost or {}).items():
        s[pd.Timestamp(d)] *= m
    return s


FRI_SUN = pd.date_range("2025-03-28", "2025-03-30")    # a Fri-Sun near the end
MON_THU = pd.date_range("2025-03-24", "2025-03-27")


def test_weekend_with_no_effect_is_not_a_lift():
    r = same_weekday_lift(series(), FRI_SUN, naive_baseline_days=MON_THU)
    assert r.naive_lift > 0.15            # the naive comparison "finds" ~+28% on average
    assert r.naive_weekday_mismatch
    assert r.ci_includes_zero
    assert abs(r.lift) < 0.05
    assert r.naive_is_artifact


def test_matching_baseline_is_never_called_an_artifact():
    r = same_weekday_lift(series(), FRI_SUN, naive_baseline_days=FRI_SUN - pd.Timedelta(weeks=1))
    assert not r.naive_is_artifact


def test_real_effect_is_detected():
    boosted = series(boost={d: 1.5 for d in FRI_SUN})
    r = same_weekday_lift(boosted, FRI_SUN)
    assert r.lift == pytest.approx(0.5, abs=0.05)
    assert not r.ci_includes_zero


def test_matching_weekdays_are_not_a_mismatch():
    r = same_weekday_lift(series(), FRI_SUN, naive_baseline_days=FRI_SUN - pd.Timedelta(weeks=1))
    assert not r.naive_weekday_mismatch


def test_uses_k_reference_weeks():
    r = same_weekday_lift(series(), FRI_SUN, n_reference_weeks=4)
    assert r.n_reference_weeks == 4 and len(r.reference_means) == 4


def test_rejects_bad_inputs():
    s = series(weeks=3)
    with pytest.raises(ValueError):
        same_weekday_lift(s, FRI_SUN)                                   # not in the data
    with pytest.raises(ValueError):
        same_weekday_lift(s, pd.date_range("2025-01-24", "2025-01-26"))  # needs 6 weeks of history
    with pytest.raises(ValueError):
        same_weekday_lift(series(), FRI_SUN, n_reference_weeks=1)
    with pytest.raises(ValueError):
        same_weekday_lift(series(), [])
