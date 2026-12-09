"""Kill-charts: one picture per verdict. The title states the conclusion, not the variable.

Each chart re-queries the data through the same DuckDB connection the pipeline
used, so what's drawn is exactly what was tested.
"""

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from redteam.checks.power import compare_means
from redteam.models import Insight, Judgement

GREY, RED, TEAL, AMBER = "#8a93a6", "#c92a2a", "#0b7a5c", "#b7791f"  # verdict colours match the UI
VERDICT_COLOR = {"KILLED": RED, "UNSUPPORTED": AMBER, "SURVIVES": TEAL}


def _layout(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0.01, "xanchor": "left", "font": {"size": 17, "weight": 700}},
        height=height, margin={"l": 50, "r": 20, "t": 80, "b": 50},
        plot_bgcolor="white", paper_bgcolor="white", legend={"orientation": "h", "y": -0.18},
        font={"family": "Inter, system-ui, sans-serif", "color": "#1b2333"},
    )
    fig.update_yaxes(gridcolor="#eceef2", zeroline=False, automargin=True)
    fig.update_xaxes(automargin=True)
    return fig


# ----------------------------------------------------------------------------- segments

def segment_chart(con: duckdb.DuckDBPyConnection, insight: Insight, judgement: Judgement) -> go.Figure:
    q = insight.question
    seg = q.segment_cols[0]
    df = con.execute(f"""
        SELECT {seg} AS segment,
               CASE WHEN {q.comparison_filter} THEN 'comparison' ELSE 'baseline' END AS grp,
               avg({q.metric}) AS mean_value
        FROM orders WHERE ({q.baseline_filter}) OR ({q.comparison_filter})
        GROUP BY ALL ORDER BY segment""").df()
    wide = df.pivot(index="segment", columns="grp", values="mean_value")
    moved = np.sign(insight.comparison_value - insight.baseline_value)
    n_same = int((np.sign(wide["comparison"] - wide["baseline"]) == moved).sum())
    word = "lower" if moved < 0 else "higher"

    if judgement.verdict == "KILLED":
        title = f"KILLED: {word} overall, but the opposite in {len(wide) - n_same} of {len(wide)} {seg} segments"
    else:
        title = f"{judgement.verdict}: {word} overall and in {n_same} of {len(wide)} {seg} segments"

    fig = make_subplots(rows=1, cols=2, column_widths=[0.28, 0.72], shared_yaxes=True,
                        subplot_titles=(f"All {seg} segments", f"Split by {seg}"))
    fig.add_bar(x=["Before", "After"], y=[insight.baseline_value, insight.comparison_value],
                marker_color=[GREY, TEAL], showlegend=False, row=1, col=1)
    after_color = RED if judgement.verdict == "KILLED" else TEAL
    fig.add_bar(x=wide.index, y=wide["baseline"], name=q.baseline_label, marker_color=GREY, row=1, col=2)
    fig.add_bar(x=wide.index, y=wide["comparison"], name=q.comparison_label, marker_color=after_color, row=1, col=2)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text=q.metric_label or q.metric, row=1, col=1)
    return _layout(fig, title)


# ----------------------------------------------------------------------------- seasonality

def seasonality_chart(con: duckdb.DuckDBPyConnection, insight: Insight, judgement: Judgement) -> go.Figure:
    q = insight.question
    treat = pd.to_datetime(list(q.treatment_days))
    naive = pd.to_datetime(list(q.naive_baseline_days))
    refs = pd.DatetimeIndex(np.concatenate([(treat - pd.Timedelta(weeks=w)).values for w in range(1, 7)]))
    lo, hi = treat.min() - pd.Timedelta(weeks=7), treat.max() + pd.Timedelta(days=7)
    daily = con.execute(f"""SELECT order_date, count(*) AS orders FROM orders
                            WHERE order_date BETWEEN DATE '{lo.date()}' AND DATE '{hi.date()}'
                            GROUP BY order_date ORDER BY order_date""").df()
    daily["order_date"] = pd.to_datetime(daily["order_date"])
    s = daily.set_index("order_date")["orders"]

    gate = next(c for c in judgement.checks if c.name == "seasonality")
    ev = gate.evidence
    title = (f"{judgement.verdict}: the '{ev['naive_lift']:+.0%}' is the weekend; "
             f"vs the same weekdays it's {ev['same_weekday_lift']:+.1%}")

    fig = go.Figure()
    fig.add_scatter(x=s.index, y=s.values, mode="lines", line={"color": "#c7ccd6"}, name="Daily orders")
    fig.add_scatter(x=refs, y=s.reindex(refs).values, mode="markers", marker={"color": TEAL, "size": 8},
                    name="Same weekdays, previous 6 weeks (honest baseline)")
    fig.add_scatter(x=naive, y=s.reindex(naive).values, mode="markers", marker={"color": GREY, "size": 9, "symbol": "x"},
                    name="Mon–Thu the analyst compared with (naive)")
    fig.add_scatter(x=treat, y=s.reindex(treat).values, mode="markers", marker={"color": RED, "size": 11},
                    name="Promo days")
    fig.update_yaxes(title_text="Orders per day")
    return _layout(fig, title)


# ----------------------------------------------------------------------------- small sample / outliers

def precision_chart(con: duckdb.DuckDBPyConnection, insight: Insight, judgement: Judgement) -> go.Figure:
    q = insight.question
    df = con.execute(f"""
        SELECT CASE WHEN {q.comparison_filter} THEN 'comparison' ELSE 'baseline' END AS grp, {q.metric} AS v
        FROM orders WHERE ({q.baseline_filter}) OR ({q.comparison_filter})""").df()
    base = df.loc[df["grp"] == "baseline", "v"].to_numpy()
    comp = df.loc[df["grp"] == "comparison", "v"].to_numpy()
    kb, kc = max(1, int(len(base) * 0.01)), max(1, int(len(comp) * 0.01))
    full = compare_means(base, comp)
    trimmed = compare_means(np.sort(base)[:-kb], np.sort(comp)[:-kc])

    rows = [(f"All {len(comp)} orders", full), ("Without the top 1% of orders", trimmed)]
    labels = [r[0] for r in rows]
    lift = [100 * r[1].rel_lift for r in rows]
    lo = [100 * r[1].ci_low / r[1].mean_baseline for r in rows]
    hi = [100 * r[1].ci_high / r[1].mean_baseline for r in rows]
    if judgement.verdict == "SURVIVES":
        title = f"SURVIVES: {full.rel_lift:+.0%}, robust to dropping the top 1%"
    else:
        tail = ("and the interval still includes zero" if trimmed.ci_includes_zero
                else "a much smaller effect than claimed")
        title = (f"{judgement.verdict}: the {full.rel_lift:+.0%} rests on a few orders; "
                 f"without them {trimmed.rel_lift:+.0%}, {tail}")

    fig = go.Figure()
    fig.add_scatter(x=lift, y=labels, mode="markers", marker={"size": 14, "color": [RED, AMBER]},
                    error_x={"type": "data", "symmetric": False,
                             "array": [h - m for h, m in zip(hi, lift)],
                             "arrayminus": [m - l for m, l in zip(lift, lo)], "thickness": 3, "width": 8},
                    showlegend=False)
    fig.add_vline(x=0, line_dash="dash", line_color=GREY)
    name = (q.metric_label or q.metric).split(" (")[0]
    fig.update_xaxes(title_text=f"Lift in avg {name} (95% CI)", ticksuffix="%")
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, title, height=320)


def kill_chart(con: duckdb.DuckDBPyConnection, insight: Insight, judgement: Judgement) -> go.Figure:
    if insight.question.kind == "daily_volume":
        return seasonality_chart(con, insight, judgement)
    if insight.question.segment_cols:
        return segment_chart(con, insight, judgement)
    return precision_chart(con, insight, judgement)


def gauge(score: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number={"suffix": " / 100", "font": {"size": 34}},
        gauge={"axis": {"range": [0, 100], "tickvals": [0, 45, 75, 100]}, "bar": {"color": "#1b2333", "thickness": 0.35},
               "steps": [{"range": [0, 45], "color": "#fdecec"}, {"range": [45, 75], "color": "#fdf3d7"},
                         {"range": [75, 100], "color": "#e6f4ef"}]},
        title={"text": "Robustness score"},
    ))
    fig.update_layout(height=240, margin={"l": 40, "r": 40, "t": 60, "b": 10},
                      paper_bgcolor="white", font={"color": "#1b2333"})
    return fig
