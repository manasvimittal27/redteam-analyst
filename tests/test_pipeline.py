"""End-to-end: proposer -> skeptic -> judge on every QuickBite scenario."""

import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from redteam.data.generate import write_variant
from redteam.data.quickbite import Config, make_variant
from redteam.judge import judge, robustness_score
from redteam.models import CheckResult, Question
from redteam.pipeline import connect_frames, connect_parquet, run
from redteam.proposer import propose, run_sql
from redteam.questions import COURIER_PAY, QUESTIONS

SRC = Path(__file__).resolve().parents[1] / "src" / "redteam"


@pytest.fixture(scope="module")
def results():
    out = {}
    for variant, q in QUESTIONS.items():
        tables, truth = make_variant(variant, Config())
        con = connect_frames(tables)
        insight, judgement = run(con, q)
        out[variant] = (con, insight, judgement, truth)
    return out


@pytest.mark.parametrize("variant", list(QUESTIONS))
def test_verdict_matches_sealed_truth(results, variant):
    _, _, judgement, truth = results[variant]
    assert judgement.verdict == truth["expected_verdict"]


@pytest.mark.parametrize("variant", list(QUESTIONS))
def test_every_number_reruns_from_its_sql(results, variant):
    con, insight, _, _ = results[variant]
    res = run_sql(con, insight.sql)
    assert res["baseline"][0] == pytest.approx(insight.baseline_value, rel=1e-3)
    assert res["comparison"][0] == pytest.approx(insight.comparison_value, rel=1e-3)
    assert res["baseline"][1] == insight.n_baseline and res["comparison"][1] == insight.n_comparison


def test_survivor_gets_a_strong_score(results):
    j = results["genuine_courier_improvement"][2]
    assert j.verdict == "SURVIVES" and j.band == "strong" and j.robustness_score >= 75


def test_killed_and_unsupported_get_no_score(results):
    for v in ("simpson_courier_pay", "seasonality_festival", "small_sample_new_cuisine"):
        assert results[v][2].robustness_score is None


# ---------- the judge's hard rules ----------

def _check(name, gate, status, score=1.0):
    return CheckResult(name=name, gate=gate, status=status, summary=name, score=score)


def test_a_failed_gate_kills_even_when_everything_else_is_perfect(results):
    """The weighted-average bug: 0 on segments + 100 elsewhere used to read as 'Survives'."""
    insight = results["genuine_courier_improvement"][1]
    checks = (_check("segment_reversal:city", True, "fail", score=0.0),
              _check("precision", False, "pass"), _check("power", False, "pass"),
              _check("outlier_sensitivity", False, "pass"))
    assert robustness_score(checks) == 75.0      # what the old formula would have said
    assert judge(insight, checks).verdict == "KILLED"


def test_weak_evidence_is_unsupported_not_killed(results):
    insight = results["genuine_courier_improvement"][1]
    checks = (_check("segment_reversal:city", True, "pass"), _check("precision", False, "fail", 0.0))
    assert judge(insight, checks).verdict == "UNSUPPORTED"


def test_reversal_on_a_mediator_does_not_kill(results):
    tables, _ = make_variant("simpson_courier_pay", Config())
    q = COURIER_PAY.model_copy(update={"segment_roles": {"city": ("mediator", "test: pay moved couriers")}})
    _, j = run(connect_frames(tables), q)
    assert j.verdict != "KILLED"


# ---------- schemas fail loudly ----------

def test_question_schema_rejects_incomplete_specs():
    with pytest.raises(ValidationError):
        Question(id="x", text="x", kind="mean_difference", metric="m")          # no filters
    with pytest.raises(ValidationError):
        Question(id="x", text="x", kind="mean_difference", metric="m", baseline_filter="1=1",
                 comparison_filter="1=1", segment_cols=("city",))               # segment without a role
    with pytest.raises(ValidationError):
        Question(id="x", text="x", kind="daily_volume")                          # no days


def test_models_are_frozen(results):
    with pytest.raises(ValidationError):
        results["simpson_courier_pay"][2].verdict = "SURVIVES"


# ---------- ground truth stays sealed ----------

@pytest.mark.parametrize("module", ["proposer", "skeptic", "judge", "pipeline", "questions", "models"])
def test_pipeline_never_imports_the_generator_or_truth(module):
    tree = ast.parse((SRC / f"{module}.py").read_text())
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any(m and (m.startswith("redteam.data") or m == "json") for m in imported)


def test_runs_from_parquet_files(tmp_path):
    write_variant("simpson_courier_pay", Config(), tmp_path / "data", tmp_path / "truth")
    con = connect_parquet(tmp_path / "data" / "simpson_courier_pay")
    assert run(con, QUESTIONS["simpson_courier_pay"])[1].verdict == "KILLED"
