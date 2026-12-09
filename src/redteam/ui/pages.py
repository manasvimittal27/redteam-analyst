"""Page renderers. Each views/*.py file calls one of these."""

import json

import streamlit as st

from redteam.charts import gauge, kill_chart
from redteam.data.quickbite import Config, make_variant
from redteam.evaluate import evaluate, metrics
from redteam.models import CheckResult
from redteam.pipeline import connect_frames, run
from redteam.questions import QUESTIONS
from redteam.ui.text import explanation, one_line_reason
from redteam.ui.theme import VERDICT, badge, esc

REPO = "https://github.com/manasvimittal27/redteam-analyst"

# variant -> (page file, short name)
CASES = {
    "simpson_courier_pay":         ("views/courier_pay.py",    "Courier pay"),
    "seasonality_festival":        ("views/festival_promo.py", "Festival promo"),
    "small_sample_new_cuisine":    ("views/new_cuisine.py",    "New cuisine"),
    "genuine_courier_improvement": ("views/control.py",        "Courier pay (control)"),
}

CHECK_TITLES = {
    "segment_reversal": "Split by {seg}",
    "seasonality": "Same-weekday comparison",
    "precision": "Precision: 95% interval",
    "power": "Sample size & power",
    "outlier_sensitivity": "Drop the top 1% of orders",
}


def seed() -> int:
    return int(st.session_state.get("seed", 42))


@st.cache_data(show_spinner="Generating QuickBite data…")
def load(variant: str, seed: int):
    return make_variant(variant, Config(seed=seed))


@st.cache_data(show_spinner=False)
def case_summary(variant: str, seed: int):
    tables, _ = load(variant, seed)
    return run(connect_frames(tables), QUESTIONS[variant])


@st.cache_data(show_spinner="Scoring the skeptic against sealed ground truth…")
def eval_summary(n_seeds: int) -> dict:
    m = metrics(evaluate(range(1, n_seeds + 1)))
    m.pop("confusion")
    return m


def check_title(c: CheckResult) -> str:
    key, _, seg = c.name.partition(":")
    return CHECK_TITLES.get(key, key).format(seg=seg or "segment")


# ----------------------------------------------------------------------------- overview

def render_overview() -> None:
    s = seed()
    results = {v: case_summary(v, s) for v in CASES}
    n_down = sum(j.verdict != "SURVIVES" for _, j in results.values())

    st.markdown("<div class='rt-eyebrow'>Portfolio project · statistical red-teaming</div>", unsafe_allow_html=True)
    st.markdown("<div class='rt-hero'>The analyst that tries to <em>kill</em> its own insights.</div>",
                unsafe_allow_html=True)
    st.markdown(
        "<div class='rt-lead'>A naive analyst makes a confident claim. A skeptic re-queries the data and attacks it "
        "for Simpson's paradox, seasonality and small samples. A deterministic judge decides: "
        "<b>KILLED</b>, <b>UNSUPPORTED</b> or <b>SURVIVES</b>. No LLM gets the final word.</div>",
        unsafe_allow_html=True)
    st.write("")
    with st.container(horizontal=True, gap="small"):
        if st.button("See the Simpson's paradox kill →", type="primary"):
            st.switch_page(CASES["simpson_courier_pay"][0])
        st.link_button("Code on GitHub", REPO)

    st.markdown(f"### Four claims. {n_down} don't survive.")
    variants = list(CASES)
    for row in (variants[:2], variants[2:]):
        cols = st.columns(2, gap="medium")
        for col, v in zip(cols, row):
            insight, j = results[v]
            page, name = CASES[v]
            struck = " rt-struck" if j.verdict == "KILLED" else ""
            with col, st.container(border=True, key=f"card-{j.verdict.lower()}-{v}"):
                st.markdown(f"<div class='rt-eyebrow'>{esc(name)}</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='rt-card-claim{struck}'>“{esc(insight.claim)}”</div>", unsafe_allow_html=True)
                st.markdown(f"{badge(j.verdict)}<div class='rt-reason'>{esc(one_line_reason(insight, j))}</div>",
                            unsafe_allow_html=True)
                st.page_link(page, label="Investigate →")

    st.markdown("### How it works")
    steps = [("1", "Proposer", "A deliberately naive analyst. One overall comparison. Every number from saved SQL."),
             ("2", "Skeptic", "Re-queries the raw rows and runs coded attacks: segments, weekdays, precision, power, outliers."),
             ("3", "Judge", "Gates first: a demonstrated artifact is killed outright. Only survivors get a robustness score.")]
    for col, (n, title, body) in zip(st.columns(3, gap="medium"), steps):
        with col, st.container(border=True):
            st.markdown(f"<span class='rt-step'>{n}</span>**{title}**", unsafe_allow_html=True)
            st.caption(body)

    st.markdown("### How often is the skeptic right?")
    m = eval_summary(10)
    a, b, c = st.columns(3, gap="medium")
    a.metric("Trap recall", f"{m['trap_recall']:.0%}", help="Planted traps not allowed to survive", border=True)
    b.metric("Exact verdict accuracy", f"{m['exact_accuracy']:.0%}", border=True)
    c.metric("False-kill rate", f"{m['false_kill_rate']:.0%}", help="Genuine effects wrongly KILLED", border=True)
    st.markdown(
        f"<div class='rt-prose' style='color:#5c6575;font-size:.9rem'>{m['n_cases']} cases: 4 scenarios × 10 seeds, "
        "scored against ground truth the pipeline never sees. <b>These are design-set results</b>: the traps and "
        "checks were built together, so this shows internal consistency, not generalisation. Held-out traps are next.</div>",
        unsafe_allow_html=True)


# ----------------------------------------------------------------------------- one case

def _attack_card(i: int, c: CheckResult) -> None:
    kind = "gate" if c.gate else "evidence"
    key = f"attack-{c.status}-{kind}-{i}"
    icon = {"pass": "✅", "fail": "❌", "abstain": "➖"}[c.status]
    if c.status == "abstain":
        tag = "<span class='rt-tag'>Not applicable</span>"
    elif c.gate:
        tag = "<span class='rt-tag rt-tag-gate'>Gate</span>"
    else:
        tag = "<span class='rt-tag'>Evidence</span>"
    with st.container(border=True, key=key):
        st.markdown(f"<span class='rt-step'>{i:02d}</span>{icon} <b>{esc(check_title(c))}</b>{tag}",
                    unsafe_allow_html=True)
        st.markdown(f"<div class='rt-prose'>{esc(c.summary)}</div>", unsafe_allow_html=True)
        if c.evidence:
            with st.expander("Evidence"):
                st.code(json.dumps(c.evidence, indent=2, default=str), language="json")


def render_case(variant: str) -> None:
    s = seed()
    tables, truth = load(variant, s)
    con = connect_frames(tables)            # the pipeline gets the data only, never `truth`
    insight, j = run(con, QUESTIONS[variant])

    st.markdown(f"<div class='rt-eyebrow'>The question · {esc(insight.question.text)}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='rt-claim'>“{esc(insight.claim)}”</div>", unsafe_allow_html=True)

    with st.container(border=True, key=f"verdict-{j.verdict.lower()}"):
        if j.robustness_score is not None:
            left, right = st.columns([3, 2], gap="medium", vertical_alignment="center")
        else:
            left, right = st.container(), None
        with left:
            st.markdown(f"<div class='rt-eyebrow'>The verdict</div>{badge(j.verdict, large=True)}",
                        unsafe_allow_html=True)
            st.markdown(f"<div class='rt-lead' style='margin:.7rem 0 .6rem'>{esc(explanation(insight, j))}</div>",
                        unsafe_allow_html=True)
        if right is not None:
            with right:
                st.plotly_chart(gauge(j.robustness_score), width="stretch", theme=None,
                                config={"displayModeBar": False})

    st.markdown("### The evidence")
    fig = kill_chart(con, insight, j)
    verdict, _, rest = fig.layout.title.text.partition(": ")
    st.markdown(f"<div class='rt-chart-title'><b style='color:{VERDICT[verdict]['fg']}'>{esc(verdict)}</b> · "
                f"{esc(rest)}</div>", unsafe_allow_html=True)
    fig.update_layout(title_text="", margin={"t": 40})   # title shown above, where it can wrap
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})

    st.markdown("### The attacks")
    st.markdown("<div class='rt-prose' style='color:#5c6575;font-size:.92rem'>Run in order on the raw rows. "
                "A failed <b>gate</b> kills the claim outright. A failed <b>evidence</b> check makes it unsupported.</div>",
                unsafe_allow_html=True)
    for i, c in enumerate(j.checks, 1):
        _attack_card(i, c)

    with st.container(border=True, key="change-mind"):
        st.markdown("**What would change my mind**")
        st.markdown(f"<div class='rt-prose'>{esc(j.what_would_change_my_mind)}</div>", unsafe_allow_html=True)

    st.markdown("### For reviewers")
    with st.expander("The SQL behind every number in the claim"):
        st.code(insight.sql, language="sql")
    with st.expander("Reveal the planted truth (the pipeline never saw this)"):
        st.code(json.dumps({k: v for k, v in truth.items() if k != "config"}, indent=2, default=str), language="json")
        ok = j.verdict == truth["expected_verdict"]
        st.markdown(f"{'✅' if ok else '❌'} The skeptic's verdict **{j.verdict}** "
                    f"{'matches' if ok else 'does not match'} the expected verdict **{truth['expected_verdict']}**.")
