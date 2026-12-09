"""Segment-reversal check: does the claim hold inside every segment?

Simpson's paradox: a trend that appears overall can weaken, vanish or reverse
inside every subgroup, because the *mix* of subgroups differs between the two
things being compared. Example: average delivery time falls overall while
rising in every city, because orders shifted toward short-trip cities.

A reversal is a FLAG, not an automatic kill. Which number is "right" depends
on cause and effect: if the segment variable is a confounder, trust the
segments; if the change itself caused the mix shift (a mediator), the overall
number can be the honest one. The judge needs a causal reason before killing.
"""

from collections.abc import Hashable
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SegmentResult:
    segment: Hashable
    n_baseline: int
    n_comparison: int
    mean_baseline: float
    mean_comparison: float
    change: float          # mean_comparison - mean_baseline
    share_baseline: float  # this segment's share of all baseline rows
    share_comparison: float
    eligible: bool         # both groups have at least min_n rows
    reverses: bool         # eligible and change has the opposite sign to the overall change


@dataclass(frozen=True)
class ReversalCheck:
    overall_baseline: float
    overall_comparison: float
    overall_change: float
    segments: tuple[SegmentResult, ...]
    n_eligible: int
    n_reversed: int
    all_reverse: bool  # every eligible segment points the other way: classic Simpson
    flagged: bool      # at least one eligible segment reverses: needs causal review


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def check_segment_reversal(
    df: pd.DataFrame,
    metric: str,
    compare_col: str,
    baseline,
    comparison,
    segment_col: str,
    min_n: int = 100,
) -> ReversalCheck:
    """Recompute a baseline-vs-comparison difference inside every segment.

    `compare_col` holds the two things being compared: periods ("before"/"after")
    or groups ("male"/"female"). `metric` is averaged per row, so a 0/1 column
    gives a rate and a numeric column gives a mean.

    Segments with fewer than `min_n` rows in either group are reported but are
    not eligible to trigger a reversal: tiny segments flip sign by chance.

    Raises:
        ValueError: on missing columns, or if baseline/comparison have no rows.
    """
    missing = {metric, compare_col, segment_col} - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    base = df[df[compare_col] == baseline]
    comp = df[df[compare_col] == comparison]
    if base.empty or comp.empty:
        raise ValueError(f"need rows for both {baseline!r} and {comparison!r} in {compare_col!r}")

    overall_b = float(base[metric].mean())
    overall_c = float(comp[metric].mean())
    overall_change = overall_c - overall_b
    overall_sign = _sign(overall_change)

    results = []
    for seg in sorted(set(base[segment_col]) | set(comp[segment_col]), key=str):
        b = base.loc[base[segment_col] == seg, metric]
        c = comp.loc[comp[segment_col] == seg, metric]
        eligible = len(b) >= min_n and len(c) >= min_n
        mb = float(b.mean()) if len(b) else float("nan")
        mc = float(c.mean()) if len(c) else float("nan")
        change = mc - mb
        reverses = bool(eligible and overall_sign != 0 and _sign(change) == -overall_sign)
        results.append(SegmentResult(
            segment=seg,
            n_baseline=len(b),
            n_comparison=len(c),
            mean_baseline=mb,
            mean_comparison=mc,
            change=change,
            share_baseline=len(b) / len(base),
            share_comparison=len(c) / len(comp),
            eligible=eligible,
            reverses=reverses,
        ))

    n_eligible = sum(r.eligible for r in results)
    n_reversed = sum(r.reverses for r in results)
    return ReversalCheck(
        overall_baseline=overall_b,
        overall_comparison=overall_c,
        overall_change=overall_change,
        segments=tuple(results),
        n_eligible=n_eligible,
        n_reversed=n_reversed,
        all_reverse=n_eligible > 0 and n_reversed == n_eligible,
        flagged=n_reversed > 0,
    )
