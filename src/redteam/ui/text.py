"""Turn a Judgement into plain English: a one-line reason (for cards) and a
one-sentence explanation (for the verdict card).

Pure functions over the pipeline's own check evidence, so every sentence is
backed by a number the skeptic computed.
"""

from redteam.models import CheckResult, Insight, Judgement


def _check(j: Judgement, prefix: str) -> CheckResult | None:
    return next((c for c in j.checks if c.name.split(":")[0] == prefix), None)


def _metric(insight: Insight) -> str:
    q = insight.question
    return (q.metric_label or q.metric or "the metric").split(" (")[0]


def _join(names: list[str]) -> str:
    names = [str(n) for n in names]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def one_line_reason(insight: Insight, j: Judgement) -> str:
    """Short reason for a card, e.g. 'Opposite in 6 of 6 cities'."""
    seg = _check(j, "segment_reversal")
    seas = _check(j, "seasonality")
    if j.verdict == "KILLED":
        if seg is not None and seg.status == "fail":
            e = seg.evidence
            return f"Opposite in {e['n_reversed']} of {e['n_eligible']} {e['segment']} segments"
        if seas is not None and seas.status == "fail":
            return f"Same-weekday lift is only {seas.evidence['same_weekday_lift']:+.1%}"
        return j.reasons[0]
    if j.verdict == "UNSUPPORTED":
        out = _check(j, "outlier_sensitivity")
        if out is not None and out.status == "fail":
            return f"Falls to {out.evidence['trimmed_rel_lift']:+.0%} without the top 1% of orders"
        prec = _check(j, "precision")
        if prec is not None and prec.status == "fail":
            return "The 95% interval includes zero"
        return j.reasons[0]
    # SURVIVES
    if seg is not None and seg.status == "pass" and seg.evidence.get("n_eligible"):
        return f"Holds in all {seg.evidence['n_eligible']} {seg.evidence['segment']} segments"
    return "Passes every check"


def explanation(insight: Insight, j: Judgement) -> str:
    """One plain-English sentence (or two) a non-statistician can follow."""
    metric = _metric(insight)
    seg = _check(j, "segment_reversal")
    seas = _check(j, "seasonality")
    went = "fell" if insight.effect_rel < 0 else "rose"

    if j.verdict == "KILLED" and seg is not None and seg.status == "fail":
        e = seg.evidence
        segs = e["segments"]
        opposite = "rose" if went == "fell" else "fell"
        gainers = sorted((s for s in segs if s["share_comparison"] > s["share_baseline"]),
                         key=lambda s: s["share_comparison"] - s["share_baseline"], reverse=True)
        where = (f"in all {e['n_eligible']} {e['segment']} segments" if e["all_reverse"]
                 else f"in {e['n_reversed']} of {e['n_eligible']} {e['segment']} segments")
        shift = f" because orders shifted toward {_join([s['segment'] for s in gainers])}" if gainers else ""
        return (f"Average {metric} {opposite} {where}. "
                f"The overall average only {went}{shift}: a change in mix, not an improvement.")

    if j.verdict == "KILLED" and seas is not None and seas.status == "fail":
        e = seas.evidence
        return (f"The promo days were compared with weekdays, and weekends are always busier. "
                f"Against the same weekdays in the previous {e['reference_weeks']} weeks, the lift is "
                f"{e['same_weekday_lift']:+.1%}, not {e['naive_lift']:+.0%}.")

    if j.verdict == "UNSUPPORTED":
        parts = []
        out = _check(j, "outlier_sensitivity")
        prec = _check(j, "precision")
        power = _check(j, "power")
        if out is not None and out.status == "fail":
            parts.append(f"without the top 1% of orders the lift is {out.evidence['trimmed_rel_lift']:+.0%}")
        if prec is not None and prec.status == "fail":
            parts.append("the 95% interval includes zero")
        if power is not None and power.status == "fail":
            parts.append(f"{power.evidence['n_smallest_group']:,} orders is too few to detect a "
                         f"{insight.question.min_effect_rel:.0%} effect "
                         f"(~{power.evidence['n_required_per_group']:,} needed)")
        detail = (_join(parts) if parts else "the evidence is too weak to decide")
        return (f"The {insight.effect_rel:+.0%} could be real, but the data can't show it: "
                f"{detail}.")

    if j.verdict == "SURVIVES":
        where = (f" overall and in every one of the {seg.evidence['n_eligible']} {seg.evidence['segment']} segments"
                 if seg is not None and seg.evidence.get("n_eligible") else "")
        return (f"Average {metric} {went} {abs(insight.effect_rel):.0%}{where}. "
                f"The interval excludes zero, the sample is large enough, and the result doesn't depend on outliers.")

    return j.reasons[0] if j.reasons else ""
