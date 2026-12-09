"""The skeptic: attacks a claim with named, coded checks.

It never trusts the proposer's numbers: it re-queries the raw rows and runs the
deterministic checks in redteam.checks. Each attack returns a CheckResult:

- gate=True   a failure means the claimed effect is a demonstrated artifact (fatal)
- gate=False  a failure means the evidence is too weak to support the claim
- score       a 0-1 robustness component, used only if the claim survives the gates
"""

import duckdb
import numpy as np
import pandas as pd

from redteam.checks.power import check_power, compare_means, outlier_sensitivity
from redteam.checks.seasonality import same_weekday_lift
from redteam.checks.segments import check_segment_reversal
from redteam.models import CheckResult, Insight


def _fmt_p(p: float) -> str:
    return "p < 0.0001" if p < 1e-4 else f"p = {p:.3g}"


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


# ----------------------------------------------------------------------------- mean_difference

def _rows(con, insight: Insight) -> pd.DataFrame:
    q = insight.question
    cols = ", ".join([q.metric, *q.segment_cols])
    sql = f"""
        SELECT CASE WHEN {q.comparison_filter} THEN 'comparison' ELSE 'baseline' END AS grp, {cols}
        FROM orders WHERE ({q.baseline_filter}) OR ({q.comparison_filter})"""
    return con.execute(sql).df()


def _segment_attacks(df: pd.DataFrame, insight: Insight) -> list[CheckResult]:
    q = insight.question
    if not q.segment_cols:
        return [CheckResult(name="segment_reversal", gate=True, status="abstain",
                            summary="No segments declared for this question; reversal check not applicable.")]
    out = []
    for col in q.segment_cols:
        role, reason = q.segment_roles[col]
        r = check_segment_reversal(df, q.metric, "grp", "baseline", "comparison", col)
        consistency = 1 - r.n_reversed / r.n_eligible if r.n_eligible else None
        evidence = {
            "segment": col, "role": role, "role_reason": reason,
            "n_reversed": r.n_reversed, "n_eligible": r.n_eligible, "all_reverse": r.all_reverse,
            "segments": [{"segment": s.segment, "change": round(s.change, 3),
                          "share_baseline": round(s.share_baseline, 3),
                          "share_comparison": round(s.share_comparison, 3)} for s in r.segments],
        }
        if not r.flagged:
            out.append(CheckResult(name=f"segment_reversal:{col}", gate=True, status="pass", evidence=evidence,
                                   score=consistency,
                                   summary=f"Holds in all {r.n_eligible} {col} segments."))
        elif role == "confounder":
            out.append(CheckResult(name=f"segment_reversal:{col}", gate=True, status="fail", evidence=evidence,
                                   score=consistency,
                                   summary=f"Reverses in {r.n_reversed} of {r.n_eligible} {col} segments while the "
                                           f"{col} mix shifted; {col} is a confounder, so the overall number is a mix artifact."))
        else:  # mediator: the change itself may have shifted the mix, so the overall number can be legitimate
            out.append(CheckResult(name=f"segment_reversal:{col}", gate=False, status="pass", evidence=evidence,
                                   score=consistency,
                                   summary=f"Reverses in {r.n_reversed} of {r.n_eligible} {col} segments, but {col} is "
                                           f"declared a mediator; the overall effect may run through the mix shift."))
    return out


def _mean_attacks(con, insight: Insight) -> list[CheckResult]:
    q = insight.question
    df = _rows(con, insight)
    base = df.loc[df["grp"] == "baseline", q.metric].to_numpy()
    comp = df.loc[df["grp"] == "comparison", q.metric].to_numpy()
    checks = _segment_attacks(df, insight)

    m = compare_means(base, comp)
    half = (m.ci_high - m.ci_low) / 2
    checks.append(CheckResult(
        name="precision", gate=False, status="fail" if m.ci_includes_zero else "pass",
        score=_clip01(1 - half / abs(m.diff)) if m.diff else 0.0,
        evidence={"diff": m.diff, "ci_low": m.ci_low, "ci_high": m.ci_high, "p_value": m.p_value,
                  "rel_lift": m.rel_lift, "n_baseline": m.n_baseline, "n_comparison": m.n_comparison},
        summary=f"Difference {m.diff:+.2f} (95% CI {m.ci_low:+.2f} to {m.ci_high:+.2f}, {_fmt_p(m.p_value)})"
                + (": the interval includes zero." if m.ci_includes_zero else "."),
    ))

    min_effect = q.min_effect_rel * abs(m.mean_baseline)
    p = check_power(base, comp, min_effect=min_effect)
    checks.append(CheckResult(
        name="power", gate=False, status="fail" if p.underpowered else "pass",
        score=_clip01(p.n_smallest_group / p.n_required_per_group),
        evidence={"min_effect": min_effect, "n_required_per_group": p.n_required_per_group,
                  "n_smallest_group": p.n_smallest_group, "sd": p.sd},
        summary=f"Detecting a {q.min_effect_rel:.0%} effect needs ~{p.n_required_per_group:,} rows per group; "
                f"smallest group has {p.n_smallest_group:,}" + (" (underpowered)." if p.underpowered else "."),
    ))

    o = outlier_sensitivity(base, comp)
    ratio = o.trimmed.diff / o.full.diff if o.full.diff else 0.0
    checks.append(CheckResult(
        name="outlier_sensitivity", gate=False, status="fail" if o.fragile else "pass",
        score=_clip01(ratio),
        evidence={"full_rel_lift": o.full.rel_lift, "trimmed_rel_lift": o.trimmed.rel_lift,
                  "trimmed_ci_low": o.trimmed.ci_low, "trimmed_ci_high": o.trimmed.ci_high,
                  "n_dropped_comparison": o.n_dropped_comparison},
        summary=f"Dropping the top 1% of rows moves the lift from {o.full.rel_lift:+.1%} to {o.trimmed.rel_lift:+.1%}"
                + (" (fragile)." if o.fragile else "."),
    ))
    return checks


# ----------------------------------------------------------------------------- daily_volume

def _volume_attacks(con, insight: Insight) -> list[CheckResult]:
    q = insight.question
    daily = con.execute("SELECT order_date, count(*) AS n FROM orders GROUP BY order_date ORDER BY order_date").df()
    series = pd.Series(daily["n"].to_numpy(dtype=float), index=pd.to_datetime(daily["order_date"]))
    s = same_weekday_lift(series, q.treatment_days, n_reference_weeks=6, naive_baseline_days=q.naive_baseline_days)
    evidence = {"naive_lift": s.naive_lift, "same_weekday_lift": s.lift, "ci_low": s.ci_low, "ci_high": s.ci_high,
                "reference_weeks": s.n_reference_weeks, "naive_weekday_mismatch": s.naive_weekday_mismatch}
    gate = CheckResult(
        name="seasonality", gate=True, status="fail" if s.naive_is_artifact else "pass", evidence=evidence,
        summary=(f"The naive baseline compares different weekdays; against the same weekdays in the previous "
                 f"{s.n_reference_weeks} weeks the lift is {s.lift:+.1%} (95% PI {s.ci_low:+.1%} to {s.ci_high:+.1%}), "
                 f"so the claimed {s.naive_lift:+.1%} is a weekday artifact.")
        if s.naive_is_artifact else
        f"The claimed lift is consistent with a same-weekday comparison ({s.lift:+.1%}).",
    )
    half = (s.ci_high - s.ci_low) / 2
    precision = CheckResult(
        name="precision", gate=False, status="fail" if s.ci_includes_zero else "pass", evidence=evidence,
        score=_clip01(1 - half / abs(s.lift)) if s.lift else 0.0,
        summary=f"Same-weekday lift {s.lift:+.1%} (95% PI {s.ci_low:+.1%} to {s.ci_high:+.1%})"
                + (": the interval includes zero." if s.ci_includes_zero else "."),
    )
    return [gate, precision]


def attack(con: duckdb.DuckDBPyConnection, insight: Insight) -> tuple[CheckResult, ...]:
    if insight.question.kind == "mean_difference":
        return tuple(_mean_attacks(con, insight))
    return tuple(_volume_attacks(con, insight))
