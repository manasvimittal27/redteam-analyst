"""Small-sample checks: how big is the effect, how precise, on how many?

Three questions the skeptic asks of any "X is up Y%" claim about a mean:

1. compare_means: what is the difference and its 95% CI (Welch, no equal-variance
   assumption)? A CI that includes 0 means the data can't rule out "no effect".
2. check_power: was the sample big enough to detect an effect that matters?
   Power is computed for a *minimum effect of interest* chosen up front, never
   for the observed effect ("observed power" just restates the p-value).
3. outlier_sensitivity: does the result survive dropping the most extreme orders?
   In small samples, one huge order can manufacture a "lift".
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats
from statsmodels.stats.power import TTestIndPower


def _as_array(values: Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or len(arr) < 2:
        raise ValueError(f"{name} needs at least 2 values, got {len(arr)}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return arr


@dataclass(frozen=True)
class MeanDiff:
    n_baseline: int
    n_comparison: int
    mean_baseline: float
    mean_comparison: float
    diff: float       # mean_comparison - mean_baseline
    rel_lift: float   # diff / mean_baseline
    ci_low: float     # Welch CI for diff
    ci_high: float
    p_value: float    # Welch two-sided t-test

    @property
    def ci_includes_zero(self) -> bool:
        return self.ci_low <= 0 <= self.ci_high


def compare_means(baseline: Sequence[float], comparison: Sequence[float], alpha: float = 0.05) -> MeanDiff:
    """Difference in means with a Welch confidence interval and p-value."""
    a = _as_array(baseline, "baseline")
    b = _as_array(comparison, "comparison")
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    diff = float(b.mean() - a.mean())
    if se == 0:
        raise ValueError("both groups have zero variance: a CI is undefined")
    dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))  # Welch–Satterthwaite
    t_crit = stats.t.ppf(1 - alpha / 2, dof)
    p_value = float(2 * stats.t.sf(abs(diff / se), dof))
    return MeanDiff(
        n_baseline=len(a),
        n_comparison=len(b),
        mean_baseline=float(a.mean()),
        mean_comparison=float(b.mean()),
        diff=diff,
        rel_lift=diff / float(a.mean()) if a.mean() != 0 else float("nan"),
        ci_low=diff - t_crit * se,
        ci_high=diff + t_crit * se,
        p_value=p_value,
    )


def required_n_per_group(sd: float, min_effect: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Rows needed per group (equal groups) to detect `min_effect` with the given power."""
    if sd <= 0 or min_effect == 0:
        raise ValueError("sd must be positive and min_effect non-zero")
    d = abs(min_effect) / sd  # Cohen's d
    n = TTestIndPower().solve_power(effect_size=d, alpha=alpha, power=power, ratio=1.0)
    return math.ceil(n)


@dataclass(frozen=True)
class PowerCheck:
    min_effect: float
    sd: float
    n_required_per_group: int
    n_smallest_group: int
    underpowered: bool


def check_power(
    baseline: Sequence[float],
    comparison: Sequence[float],
    min_effect: float,
    alpha: float = 0.05,
    power: float = 0.8,
) -> PowerCheck:
    """Is the smaller group big enough to detect `min_effect` (in metric units)?

    The SD is taken from the baseline group: it's usually the larger, more stable
    group, and it isn't inflated by whatever is unusual about the comparison.
    """
    a = _as_array(baseline, "baseline")
    b = _as_array(comparison, "comparison")
    sd = float(a.std(ddof=1))
    n_req = required_n_per_group(sd, min_effect, alpha, power)
    smallest = min(len(a), len(b))
    return PowerCheck(min_effect, sd, n_req, smallest, underpowered=smallest < n_req)


@dataclass(frozen=True)
class OutlierCheck:
    full: MeanDiff
    trimmed: MeanDiff
    n_dropped_baseline: int
    n_dropped_comparison: int
    fragile: bool  # sign flips, significance is lost, or the effect more than halves


def outlier_sensitivity(
    baseline: Sequence[float],
    comparison: Sequence[float],
    drop_top_share: float = 0.01,
    alpha: float = 0.05,
) -> OutlierCheck:
    """Re-run compare_means after dropping the top `drop_top_share` of each group (at least 1 row)."""
    if not 0 < drop_top_share < 0.5:
        raise ValueError(f"drop_top_share must be in (0, 0.5), got {drop_top_share}")
    a = _as_array(baseline, "baseline")
    b = _as_array(comparison, "comparison")
    ka = max(1, int(len(a) * drop_top_share))
    kb = max(1, int(len(b) * drop_top_share))
    full = compare_means(a, b, alpha)
    trimmed = compare_means(np.sort(a)[:-ka], np.sort(b)[:-kb], alpha)

    sign_flip = (full.diff > 0) != (trimmed.diff > 0)
    lost_significance = full.p_value < alpha <= trimmed.p_value
    halved = abs(trimmed.diff) < 0.5 * abs(full.diff)
    return OutlierCheck(full, trimmed, ka, kb, fragile=bool(sign_flip or lost_significance or halved))
