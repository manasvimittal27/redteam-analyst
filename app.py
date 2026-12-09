"""Red-Team Analyst: Streamlit demo.

    streamlit run app.py

Synthetic data: QuickBite is fictional. The pipeline never sees ground truth;
this app only reveals it after the verdict, in a clearly labelled section.
"""

import sys
from pathlib import Path

# Lets the app import the package on Streamlit Community Cloud without `pip install -e .`
sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st  # noqa: E402

from redteam.charts import VERDICT_COLOR, gauge, kill_chart  # noqa: E402
from redteam.data.quickbite import Config, make_variant  # noqa: E402
from redteam.evaluate import evaluate, metrics  # noqa: E402
from redteam.pipeline import connect_frames, run  # noqa: E402
from redteam.questions import QUESTIONS  # noqa: E402

REPO = "https://github.com/manasvimittal27/redteam-analyst"
SCENARIOS = {
    "Courier pay: 'deliveries got 12% faster'": "simpson_courier_pay",
    "Festival promo: 'orders up 39%'": "seasonality_festival",
    "New cuisine: 'order value up 37%'": "small_sample_new_cuisine",
    "Courier pay: a genuine improvement (control)": "genuine_courier_improvement",
}
ICON = {"pass": "✅", "fail": "❌", "abstain": "➖"}

st.set_page_config(page_title="Red-Team Analyst", page_icon="🛡️", layout="wide")


@st.cache_data(show_spinner="Generating QuickBite data…")
def load(variant: str, seed: int):
    return make_variant(variant, Config(seed=seed))


@st.cache_data(show_spinner="Scoring the skeptic against sealed ground truth…")
def eval_summary(n_seeds: int):
    m = metrics(evaluate(range(1, n_seeds + 1)))
    m.pop("confusion")
    return m


def badge(verdict: str) -> str:
    return (f"<span style='background:{VERDICT_COLOR[verdict]};color:white;padding:6px 16px;"
            f"border-radius:999px;font-weight:800;letter-spacing:.04em'>{verdict}</span>")


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🛡️ Red-Team Analyst")
    page = st.radio("Page", ["Overview", *SCENARIOS], label_visibility="collapsed")
    seed = st.number_input("Data seed", min_value=1, max_value=10_000, value=42,
                           help="A different seed generates a different, equally valid QuickBite year.")
    st.caption("Synthetic data: QuickBite is a fictional food-delivery marketplace.")
    st.markdown(f"[Code on GitHub]({REPO})")


# ----------------------------------------------------------------------------- overview
def overview():
    st.title("The analyst that tries to kill its own insights")
    st.markdown(
        "Most AI analysts confidently report the wrong insight. This one has a **red team**: every claim is "
        "attacked for Simpson's paradox, seasonality and small samples, and only what survives gets a score. "
        "*Red-teaming here means attacking the **conclusion**, not the model.*")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**1 · Proposer**  \nA deliberately naive analyst. Answers with one overall comparison. "
                "Every number comes from saved SQL.")
    c2.markdown("**2 · Skeptic**  \nRe-queries the raw rows and runs coded attacks: segment reversal, "
                "same-weekday seasonality, precision, power, outliers.")
    c3.markdown("**3 · Judge**  \nDeterministic. Gates first: a demonstrated artifact is **KILLED**. "
                "Weak evidence is **UNSUPPORTED**. Only survivors get a robustness score.")

    st.subheader(f"Verdicts for seed {seed}")
    rows = []
    for label, variant in SCENARIOS.items():
        tables, _ = load(variant, seed)
        insight, j = run(connect_frames(tables), QUESTIONS[variant])
        rows.append({"Scenario": label, "Naive claim": insight.claim, "Verdict": j.verdict,
                     "Robustness": f"{j.robustness_score:.1f}" if j.robustness_score is not None else "–"})
    st.dataframe(rows, hide_index=True, width="stretch")

    st.subheader("How often is the skeptic right?")
    m = eval_summary(10)
    a, b, c = st.columns(3)
    a.metric("Trap recall", f"{m['trap_recall']:.0%}", help="Planted traps not allowed to survive")
    b.metric("Exact verdict accuracy", f"{m['exact_accuracy']:.0%}")
    c.metric("False-kill rate", f"{m['false_kill_rate']:.0%}", help="Genuine effects wrongly KILLED")
    st.caption(f"{m['n_cases']} cases: 4 scenarios × 10 seeds. **Design-set results**: the traps and checks were "
               "built together, so this shows internal consistency, not generalisation.")


# ----------------------------------------------------------------------------- one scenario
def scenario(label: str):
    variant = SCENARIOS[label]
    tables, truth = load(variant, seed)
    con = connect_frames(tables)   # the pipeline gets the data only, never `truth`
    insight, j = run(con, QUESTIONS[variant])

    st.caption("Synthetic data: QuickBite is fictional.")
    st.title(insight.question.text)

    st.subheader("1 · The naive claim")
    st.info(f"“{insight.claim}”")
    with st.expander("The SQL behind every number"):
        st.code(insight.sql, language="sql")

    st.subheader("2 · The skeptic's attacks")
    for c in j.checks:
        gate = " · **gate**" if c.gate else ""
        st.markdown(f"{ICON[c.status]} **{c.name}**{gate}: {c.summary}")

    st.subheader("3 · The verdict")
    left, right = st.columns([2, 1])
    with left:
        st.markdown(badge(j.verdict), unsafe_allow_html=True)
        st.markdown("\n".join(f"- {r}" for r in j.reasons))
        st.markdown(f"**What would change my mind:** {j.what_would_change_my_mind}")
    with right:
        if j.robustness_score is not None:
            st.plotly_chart(gauge(j.robustness_score), width="stretch", theme=None)
        else:
            st.caption("No robustness score: only claims that pass every check are scored.")

    st.subheader("4 · The chart")
    st.plotly_chart(kill_chart(con, insight, j), width="stretch", theme=None)

    with st.expander("Reveal the planted truth (the pipeline never saw this)"):
        st.json({k: v for k, v in truth.items() if k != "config"})
        match = "✅ matches" if j.verdict == truth["expected_verdict"] else "❌ does not match"
        st.markdown(f"Skeptic's verdict **{j.verdict}** {match} the expected verdict **{truth['expected_verdict']}**.")


if page == "Overview":
    overview()
else:
    scenario(page)
