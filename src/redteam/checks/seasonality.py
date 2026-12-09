"""Seasonality check: compare like with like.

Food delivery has a strong weekly cycle, so "promo weekend vs the Mon-Thu before
it" finds a lift every single weekend. The honest comparison is the same
weekdays in previous weeks. One previous week is too noisy, so this check uses
several and asks: is the treatment period outside normal week-to-week variation?

Method: for each of k reference weeks, average the metric over the same weekdays
(treatment days shifted back by 1..k weeks). The treatment mean is compared with
the mean of those k values, using a prediction interval:

    diff ± t(k-1) · sd_ref · sqrt(1 + 1/k)

where sd_ref is the week-to-week standard deviation. The interval is reported as
a relative lift. Known limitation: steady growth makes older weeks slightly
smaller, biasing the lift up by roughly (k+1)/2 weeks of growth.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class SeasonalityCheck:
    n_treatment_days: int
    n_reference_weeks: int
    treatment_mean: float
    reference_means: tuple[float, ...]  # one per reference week, most recent first
    reference_mean: float
    lift: float                         # treatment_mean / reference_mean - 1
    ci_low: float                       # prediction interval on the lift
    ci_high: float
    naive_lift: float | None            # vs the analyst's chosen baseline days, if given
    naive_weekday_mismatch: bool        # naive baseline days don't match treatment weekdays

    @property
    def ci_includes_zero(self) -> bool:
        return self.ci_low <= 0 <= self.ci_high

    @property
    def naive_is_artifact(self) -> bool:
        """The naive baseline used different weekdays AND its lift lies outside the honest interval."""
        return (self.naive_lift is not None and self.naive_weekday_mismatch
                and not (self.ci_low <= self.naive_lift <= self.ci_high))


def same_weekday_lift(
    daily: pd.Series,
    treatment_days: Sequence,
    n_reference_weeks: int = 6,
    naive_baseline_days: Sequence | None = None,
    alpha: float = 0.05,
) -> SeasonalityCheck:
    """`daily` is a Series indexed by date (one value per day, e.g. order count).

    Raises:
        ValueError: on an empty treatment period, fewer than 2 reference weeks,
        or reference days missing from `daily`.
    """
    if n_reference_weeks < 2:
        raise ValueError("need at least 2 reference weeks to estimate week-to-week variation")
    treat = pd.DatetimeIndex(pd.to_datetime(list(treatment_days)))
    if treat.empty:
        raise ValueError("treatment_days is empty")
    daily = daily.copy()
    daily.index = pd.DatetimeIndex(pd.to_datetime(daily.index))

    missing = treat.difference(daily.index)
    if len(missing):
        raise ValueError(f"treatment days missing from data: {list(missing.date)}")
    ref_means = []
    for w in range(1, n_reference_weeks + 1):
        days = treat - pd.Timedelta(weeks=w)
        if len(days.difference(daily.index)):
            raise ValueError(f"not enough history: reference week -{w} is missing from data")
        ref_means.append(float(daily[days].mean()))

    k = n_reference_weeks
    treatment_mean = float(daily[treat].mean())
    ref = np.array(ref_means)
    ref_mean = float(ref.mean())
    half = stats.t.ppf(1 - alpha / 2, k - 1) * ref.std(ddof=1) * np.sqrt(1 + 1 / k)
    diff = treatment_mean - ref_mean

    naive_lift, mismatch = None, False
    if naive_baseline_days is not None:
        base = pd.DatetimeIndex(pd.to_datetime(list(naive_baseline_days)))
        naive_lift = float(treatment_mean / float(daily[base].mean()) - 1)
        mismatch = set(base.day_of_week) != set(treat.day_of_week)

    return SeasonalityCheck(
        n_treatment_days=len(treat),
        n_reference_weeks=k,
        treatment_mean=treatment_mean,
        reference_means=tuple(ref_means),
        reference_mean=ref_mean,
        lift=diff / ref_mean,
        ci_low=float((diff - half) / ref_mean),
        ci_high=float((diff + half) / ref_mean),
        naive_lift=naive_lift,
        naive_weekday_mismatch=mismatch,
    )
