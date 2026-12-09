"""The judge: gates first, then a robustness score for survivors.

Deterministic. No LLM can override it:

1. Any failed GATE check  -> KILLED. The claimed effect is a demonstrated artifact.
   No averaging: one fatal flaw is enough.
2. Any failed evidence check -> UNSUPPORTED. Not shown to be wrong, just not shown.
3. Otherwise compute the robustness score (0-100), a weighted average of the
   checks' 0-1 components. Score < 45 -> UNSUPPORTED; 45-74 -> SURVIVES (fragile);
   >= 75 -> SURVIVES (strong).

The weights are a starting proposal, to be tuned on held-out cases, never on
the demo cases.
"""

from redteam.models import CheckResult, Insight, Judgement

WEIGHTS = {"precision": 30, "power": 25, "segment_reversal": 25, "outlier_sensitivity": 20}
STRONG, FRAGILE = 75.0, 45.0


def robustness_score(checks: tuple[CheckResult, ...]) -> float | None:
    parts = [(WEIGHTS[c.name.split(":")[0]], c.score) for c in checks
             if c.score is not None and c.name.split(":")[0] in WEIGHTS]
    if not parts:
        return None
    total = sum(w for w, _ in parts)
    return round(100 * sum(w * s for w, s in parts) / total, 1)


CHANGE_MY_MIND = {
    "segment_reversal": "Evidence that the {seg} mix shift was caused by the change itself (making {seg} a mediator), "
                        "or a randomised rollout across matched {seg} segments.",
    "seasonality": "A comparison against the same weekdays with a holdout group that didn't get the promo.",
    "precision": "More data: the interval must exclude zero before the claim can be acted on.",
    "power": "Keep collecting until each group reaches the required sample size, then re-test.",
    "outlier_sensitivity": "A pre-registered rule on outliers (e.g. exclude catering orders) and a result that holds "
                           "both with and without them.",
}


def judge(insight: Insight, checks: tuple[CheckResult, ...]) -> Judgement:
    failed_gates = [c for c in checks if c.gate and c.status == "fail"]
    failed_evidence = [c for c in checks if not c.gate and c.status == "fail"]

    def change(c: CheckResult) -> str:
        key = c.name.split(":")[0]
        seg = c.name.split(":")[1] if ":" in c.name else ""
        return CHANGE_MY_MIND[key].format(seg=seg)

    if failed_gates:
        return Judgement(question_id=insight.question.id, claim=insight.claim, verdict="KILLED",
                         robustness_score=None, band=None,
                         reasons=tuple(c.summary for c in failed_gates),
                         what_would_change_my_mind=change(failed_gates[0]), checks=checks)

    if failed_evidence:
        return Judgement(question_id=insight.question.id, claim=insight.claim, verdict="UNSUPPORTED",
                         robustness_score=None, band=None,
                         reasons=tuple(c.summary for c in failed_evidence),
                         what_would_change_my_mind=change(failed_evidence[0]), checks=checks)

    score = robustness_score(checks)
    if score is None or score < FRAGILE:
        return Judgement(question_id=insight.question.id, claim=insight.claim, verdict="UNSUPPORTED",
                         robustness_score=score, band=None,
                         reasons=(f"Passed every check, but the robustness score is only {score}.",),
                         what_would_change_my_mind=CHANGE_MY_MIND["precision"], checks=checks)

    return Judgement(question_id=insight.question.id, claim=insight.claim, verdict="SURVIVES",
                     robustness_score=score, band="strong" if score >= STRONG else "fragile",
                     reasons=tuple(c.summary for c in checks if c.status == "pass"),
                     what_would_change_my_mind="A segment where the effect reverses, or a randomised test "
                                               "that fails to reproduce it.",
                     checks=checks)
