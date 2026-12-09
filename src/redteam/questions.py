"""Stakeholder questions for each QuickBite scenario.

These are the *inputs* an analyst receives ("did the new courier pay work?").
They contain no answers. Ground truth lives only in ground_truth/*.json and is
read only by the evaluation harness.

Segment roles are declared up front with a reason, because a reversal inside a
segment only kills a claim when the segment is a confounder (see trap catalogue 03).
"""

from redteam.models import Question

COURIER_PAY = Question(
    id="courier_pay_speed",
    text="Did the new courier pay (from 2025-07-01) make deliveries faster?",
    kind="mean_difference",
    metric="delivery_minutes",
    metric_label="delivery time (minutes)",
    baseline_filter="order_date < DATE '2025-07-01'",
    comparison_filter="order_date >= DATE '2025-07-01'",
    baseline_label="before it",
    comparison_label="after the new pay",
    segment_cols=("city",),
    segment_roles={"city": ("confounder",
                            "Which city an order comes from is driven by customer demand; "
                            "courier pay cannot move customers between cities.")},
    min_effect_rel=0.03,
)

FEST25 = Question(
    id="fest25_orders",
    text="Did the FEST25 promo (Fri 17 - Sun 19 Oct 2025) lift daily orders?",
    kind="daily_volume",
    treatment_days=("2025-10-17", "2025-10-18", "2025-10-19"),
    naive_baseline_days=("2025-10-13", "2025-10-14", "2025-10-15", "2025-10-16"),
)

POKE_AOV = Question(
    id="poke_aov",
    text="Does the new Poke cuisine (launched 2025-12-29) raise average order value?",
    kind="mean_difference",
    metric="order_value",
    metric_label="order value (₹)",
    baseline_filter="order_date BETWEEN DATE '2025-12-29' AND DATE '2025-12-31' AND cuisine <> 'Poke'",
    comparison_filter="order_date BETWEEN DATE '2025-12-29' AND DATE '2025-12-31' AND cuisine = 'Poke'",
    baseline_label="for the rest of the menu",
    comparison_label="for Poke",
    min_effect_rel=0.10,
)

QUESTIONS = {
    "simpson_courier_pay": COURIER_PAY,
    "genuine_courier_improvement": COURIER_PAY,
    "seasonality_festival": FEST25,
    "small_sample_new_cuisine": POKE_AOV,
}
