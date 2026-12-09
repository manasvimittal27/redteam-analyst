"""Denominator check: never report a rate without its n and its uncertainty.

"Conversion up 50%" can mean 2 -> 3 orders. This check turns a raw count into
a rate with its sample size and a 95% confidence interval, so the skeptic can
tell a real change from noise.
"""

from dataclasses import dataclass

from statsmodels.stats.proportion import proportion_confint


@dataclass(frozen=True)
class Rate:
    """A proportion with its denominator and confidence interval.

    Frozen so that a check result can't be altered after it is computed:
    the judge must see exactly what the skeptic measured.
    """

    successes: int
    n: int
    rate: float
    ci_low: float
    ci_high: float


def describe_rate(successes: int, n: int, alpha: float = 0.05) -> Rate:
    """Return successes / n with a Wilson confidence interval.

    Wilson is used instead of the normal ("Wald") approximation because Wald
    breaks down for small n or rates near 0 or 1: it can give intervals that
    dip below 0 or collapse to zero width (e.g. 0 out of 20 gives [0, 0]).

    Raises:
        ValueError: if n <= 0, or successes is outside [0, n].
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be between 0 and n ({n}), got {successes}")

    ci_low, ci_high = proportion_confint(successes, n, alpha=alpha, method="wilson")
    return Rate(
        successes=successes,
        n=n,
        rate=successes / n,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
    )
