"""Typed objects passed between proposer, skeptic and judge.

Every agent speaks in these schemas, validated by Pydantic. A malformed object
fails loudly instead of flowing downstream as a plausible-looking guess.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Verdict = Literal["KILLED", "UNSUPPORTED", "SURVIVES"]
CheckStatus = Literal["pass", "fail", "abstain"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Question(_Frozen):
    """What a stakeholder asked. Contains no answers: the pipeline may read it."""

    id: str
    text: str
    kind: Literal["mean_difference", "daily_volume"]
    # mean_difference: compare the mean of `metric` between two row filters
    metric: str | None = None
    metric_label: str | None = None       # human name for the metric, e.g. "delivery time"
    baseline_filter: str | None = None     # SQL boolean expression over `orders`
    comparison_filter: str | None = None
    baseline_label: str = "baseline"
    comparison_label: str = "comparison"
    segment_cols: tuple[str, ...] = ()
    segment_roles: dict[str, tuple[Literal["confounder", "mediator"], str]] = Field(default_factory=dict)
    min_effect_rel: float = 0.10          # smallest relative effect worth acting on, agreed up front
    # daily_volume: compare daily order counts on treatment days vs the analyst's baseline days
    treatment_days: tuple[str, ...] = ()
    naive_baseline_days: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _fields_for_kind(self):
        if self.kind == "mean_difference":
            if not (self.metric and self.baseline_filter and self.comparison_filter):
                raise ValueError("mean_difference needs metric, baseline_filter and comparison_filter")
            for col in self.segment_cols:
                if col not in self.segment_roles:
                    raise ValueError(f"segment {col!r} needs a declared causal role and a reason")
        if self.kind == "daily_volume" and not (self.treatment_days and self.naive_baseline_days):
            raise ValueError("daily_volume needs treatment_days and naive_baseline_days")
        return self


class Insight(_Frozen):
    """A claim made by the proposer. Every number in it came from `sql`."""

    question: Question
    claim: str                 # one sentence, as a naive analyst would write it
    effect_rel: float          # relative effect the claim reports (e.g. -0.12 = 12% lower)
    baseline_value: float
    comparison_value: float
    n_baseline: int
    n_comparison: int
    sql: str                   # the exact query that produced the numbers above


class CheckResult(_Frozen):
    name: str
    gate: bool                 # True: a failure kills the claim outright
    status: CheckStatus
    summary: str               # one human-readable line
    evidence: dict = Field(default_factory=dict)
    score: float | None = None  # 0-1 robustness component, for checks that feed the score


class Judgement(_Frozen):
    question_id: str
    claim: str
    verdict: Verdict
    robustness_score: float | None   # 0-100, only for claims that SURVIVE the gates
    band: Literal["strong", "fragile"] | None
    reasons: tuple[str, ...]
    what_would_change_my_mind: str
    checks: tuple[CheckResult, ...]
