"""The proposer: a deliberately naive analyst.

It answers the stakeholder's question the way a rushed analyst would (one
overall comparison, no segments, no seasonality, no uncertainty) and states
the result as a confident claim. It is naive on purpose: the skeptic needs
real mistakes to catch.

Rule: every number in an Insight comes from the SQL stored alongside it.
"""

import duckdb

from redteam.models import Insight, Question


def _mean_difference_sql(q: Question) -> str:
    return f"""
SELECT
    CASE WHEN {q.comparison_filter} THEN 'comparison' ELSE 'baseline' END AS grp,
    avg({q.metric})  AS mean_value,
    count(*)         AS n
FROM orders
WHERE ({q.baseline_filter}) OR ({q.comparison_filter})
GROUP BY grp
ORDER BY grp
""".strip()


def _daily_volume_sql(q: Question) -> str:
    treat = ", ".join(f"DATE '{d}'" for d in q.treatment_days)
    base = ", ".join(f"DATE '{d}'" for d in q.naive_baseline_days)
    return f"""
WITH daily AS (
    SELECT order_date, count(*) AS orders FROM orders GROUP BY order_date
)
SELECT
    CASE WHEN order_date IN ({treat}) THEN 'comparison' ELSE 'baseline' END AS grp,
    avg(orders) AS mean_value,
    count(*)    AS n
FROM daily
WHERE order_date IN ({treat}) OR order_date IN ({base})
GROUP BY grp
ORDER BY grp
""".strip()


def run_sql(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, tuple[float, int]]:
    rows = con.execute(sql).fetchall()
    return {grp: (float(mean), int(n)) for grp, mean, n in rows}


def propose(con: duckdb.DuckDBPyConnection, q: Question) -> Insight:
    sql = _mean_difference_sql(q) if q.kind == "mean_difference" else _daily_volume_sql(q)
    res = run_sql(con, sql)
    if set(res) != {"baseline", "comparison"}:
        raise ValueError(f"query for {q.id!r} did not return both groups: got {sorted(res)}")
    (b, nb), (c, nc) = res["baseline"], res["comparison"]
    effect = c / b - 1

    if q.kind == "mean_difference":
        direction = "higher" if effect > 0 else "lower"
        claim = (f"Average {q.metric_label or q.metric} is {abs(effect):.0%} {direction} "
                 f"{q.comparison_label} ({c:.1f}) than {q.baseline_label} ({b:.1f}).")
    else:
        claim = (f"The promo {'lifted' if effect > 0 else 'reduced'} daily orders by {abs(effect):.0%} "
                 f"({b:.0f} → {c:.0f} orders/day).")
    return Insight(question=q, claim=claim, effect_rel=effect, baseline_value=b, comparison_value=c,
                   n_baseline=nb, n_comparison=nc, sql=sql)
