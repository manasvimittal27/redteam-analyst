"""Survivorship check: who disappeared from the table before anyone analysed it?

A table of "active restaurants" silently drops every restaurant that closed.
Since weak restaurants close first, the survivors' average looks better every
month even if no restaurant improved. This module provides two checks:

- check_missing_cohort: what share of the original cohort is missing?
- survivorship_gap: how much does dropping them move the metric?
"""

from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class CohortAudit:
    """How much of the original cohort is still present in the analysed data."""

    cohort_size: int
    present: int
    missing: int
    missing_share: float
    unexpected: int  # analysed ids that were never in the cohort
    flagged: bool


def check_missing_cohort(
    cohort_ids: Iterable[Hashable],
    analysed_ids: Iterable[Hashable],
    max_missing_share: float = 0.05,
) -> CohortAudit:
    """Compare the ids that should be in an analysis with the ids that are.

    Flags the analysis when more than `max_missing_share` of the cohort is
    missing, or when it contains ids from outside the cohort (a sign the
    cohort definition and the analysed table don't match).

    Raises:
        ValueError: if the cohort is empty or the threshold is not in [0, 1].
    """
    if not 0 <= max_missing_share <= 1:
        raise ValueError(f"max_missing_share must be in [0, 1], got {max_missing_share}")
    cohort = set(cohort_ids)
    if not cohort:
        raise ValueError("cohort is empty")
    analysed = set(analysed_ids)

    present = len(cohort & analysed)
    missing = len(cohort) - present
    unexpected = len(analysed - cohort)
    share = missing / len(cohort)
    return CohortAudit(
        cohort_size=len(cohort),
        present=present,
        missing=missing,
        missing_share=share,
        unexpected=unexpected,
        flagged=share > max_missing_share or unexpected > 0,
    )


@dataclass(frozen=True)
class SurvivorshipGap:
    """The metric on survivors only vs. on the full cohort."""

    n_full: int
    n_survivors: int
    mean_survivors: float
    mean_full: float
    gap: float  # mean_survivors - mean_full: how much survivorship flatters the metric


def survivorship_gap(values: Sequence[float], survived: Sequence[bool]) -> SurvivorshipGap:
    """Recompute a mean with the non-survivors put back in.

    `values` holds one value per cohort member, using the last known value for
    members that dropped out (e.g. a closed restaurant's final rating).

    Raises:
        ValueError: if the inputs differ in length, are empty, or have no survivors.
    """
    if len(values) != len(survived):
        raise ValueError(f"length mismatch: {len(values)} values vs {len(survived)} flags")
    if not values:
        raise ValueError("no values given")
    kept = [v for v, s in zip(values, survived) if s]
    if not kept:
        raise ValueError("no survivors: nothing to compare")

    mean_full = sum(values) / len(values)
    mean_survivors = sum(kept) / len(kept)
    return SurvivorshipGap(
        n_full=len(values),
        n_survivors=len(kept),
        mean_survivors=mean_survivors,
        mean_full=mean_full,
        gap=mean_survivors - mean_full,
    )
