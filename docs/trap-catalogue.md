# Trap catalogue

One entry per statistical trap the skeptic hunts for. Each entry links the
concept to the code that detects it.

**Verdict vocabulary used throughout:**
- **KILLED**: the skeptic showed the effect is an artifact (reversal, broken denominator, seasonal pattern).
- **UNSUPPORTED**: not enough evidence to decide (interval includes zero, or the test is underpowered). It may still be true.
- **SURVIVES**: passed every gate; reported with effect size, 95% CI and n.

---

## 01 · Denominators: what a % hides

**Definition.** A percentage or relative change reported without the count
behind it. Small denominators make large percentages cheap: one extra order
on a base of two is "+50%". The fix is to always report n and an interval.

**Classic example (from `notebooks/01_denominators.ipynb`).**

| | 2 → 3 of 100 | 200 → 300 of 10,000 |
|---|---|---|
| Naive lift | +50% | +50% |
| Before, 95% Wilson CI | 2.0% [0.6%, 7.0%] | 2.0% [1.7%, 2.3%] |
| After, 95% Wilson CI | 3.0% [1.0%, 8.5%] | 3.0% [2.7%, 3.4%] |
| Two-proportion z-test p | 0.65 | 0.000006 |

Same headline, opposite verdicts.

**Detection.**
```python
from redteam.checks.denominator import describe_rate

describe_rate(successes: int, n: int, alpha: float = 0.05) -> Rate
# Rate(successes, n, rate, ci_low, ci_high), Wilson interval
```
Used together with a two-proportion z-test (`statsmodels.stats.proportion.proportions_ztest`)
when comparing two periods or groups.

**Verdict rule.**
- **UNSUPPORTED** if the difference between the two rates is not significant
  (two-proportion test p ≥ 0.05). Overlapping CIs are shown for explanation,
  but the decision uses the test, because CI overlap is a conservative screen.
- **KILLED** if the claim's denominator is wrong: e.g. the rate is computed
  on a filtered subset (only "active" users) while the claim is about everyone.
  *(Detected by the denominator audit, built with trap 04, survivorship.)*
- Otherwise the claim passes this gate; it must still report n and the CI.

**Why Wilson, not the normal approximation.** The normal (Wald) interval
fails at small n and at rates near 0 or 1: for 0 successes out of 20 it gives
[0%, 0%], claiming certainty from 20 observations. Wilson gives [0%, 16.1%].

**Interview line.** "A 50% lift tells you nothing until you know the n. On 100
users it's noise; on 10,000 it's real."

---

## 02 · Survivorship & selection: who got into the data?

**Definition.** The analysed table was filtered by the very outcome being
measured. Units that failed (closed restaurants, churned users, cancelled
orders) silently vanish, so whatever is left looks better than reality.

**Classic examples.** Wald's bombers (armour where the holes *aren't*);
Literary Digest 1936 (2.4M responses, wrong winner, self-selected sample).

**QuickBite example (from `notebooks/02_survivorship.ipynb`).** 1,000
restaurants with *fixed* true quality; low-rated ones close more often.

| | Month 1 | Month 12 |
|---|---|---|
| Active restaurants | 1,000 | 731 |
| Avg rating, active only (naive) | 3.97 | 4.09 |
| Avg rating, full cohort (closed at last rating) | 3.97 | 3.95 |

Naive read: "restaurant quality is rising." Reality: nobody improved; 27% of
the cohort, mostly the weakest, dropped out of the table.

**Detection.**
```python
from redteam.checks.survivorship import check_missing_cohort, survivorship_gap

check_missing_cohort(cohort_ids, analysed_ids, max_missing_share=0.05) -> CohortAudit
# cohort_size, present, missing, missing_share, unexpected, flagged

survivorship_gap(values, survived) -> SurvivorshipGap
# mean_survivors vs mean_full (dropouts at last-known value), gap
```

**Verdict rule.**
- **Gate:** flag if more than 5% of the original cohort is missing, or the
  analysed table contains ids outside the cohort.
- **KILLED** if the gate is flagged *and* putting the dropouts back removes
  or reverses the claimed trend (we demonstrated the mechanism).
- **UNSUPPORTED** if the gate is flagged but last-known values aren't
  available, so the size of the bias can't be measured.

**Caveat.** Last-known values are an imperfect fix: units often drop out
right after a bad period, so their last value understates their typical one.

**Interview line.** "Before trusting a trend in an 'active' table, ask what
was filtered out before the table existed."

---

## 03 · Confounding & Simpson's paradox

**Definition.** A difference that appears overall weakens, vanishes or
reverses inside the subgroups, because the mix of subgroups differs between
the two things being compared. The overall number is a weighted average, and
the weights moved.

**Classic example: Berkeley admissions, 1973 (real data).** Men were admitted
at 44.5% and women at 30.4% overall (−14 points), yet women had the higher
admit rate in 4 of the 6 largest departments. Women applied mostly to
departments that rejected most applicants of either gender.

**QuickBite example (Case B, `notebooks/03_simpson.ipynb`).** After the new
courier pay, average delivery time fell from 35.2 to 31.3 minutes (−11%),
while **every one of 4 cities got slower**. Short-trip cities went from about
30% to 59% of orders.

**Detection.**
```python
from redteam.checks.segments import check_segment_reversal

check_segment_reversal(df, metric, compare_col, baseline, comparison,
                       segment_col, min_n=100) -> ReversalCheck
# overall_change, per-segment change & mix shares, n_reversed, all_reverse, flagged
```
Segments with fewer than `min_n` rows in either group are reported but can't
trigger a reversal: tiny segments flip sign by chance.

**Verdict rule.**
- **Gate:** `flagged` (any eligible segment points the opposite way) sends the
  claim to causal review. A reversal alone is **not** an automatic kill.
- **KILLED** if the segment variable is a **confounder** (it drives both the
  mix and the outcome, independently of the change being evaluated), so the
  per-segment comparison is the honest one.
- If the change itself caused the mix shift, the segment is a **mediator**:
  the overall number can be right, and the report must explain the mechanism.
- **UNSUPPORTED** if the causal direction can't be established from the data.

**Interview line.** "Before trusting an overall comparison, split it by the
segments that could differ in mix, and if it flips, ask whether that segment
is a confounder or a mediator."

---

## 04 · Small samples, confidence intervals & power

**Definition.** An effect estimated from too little data. Precision grows
only with √n, small groups produce the most extreme results by chance, and in
a small sample one unusual row can manufacture an effect.

**Classic example.** Rankings of schools, hospitals or stores by average
outcome: both the "best" and "worst" lists are dominated by the smallest
units. In `notebooks/04_small_samples.ipynb`, 200 restaurants with
*identical* true AOV: the top-10 and bottom-10 have a median of 10 orders,
versus 50 for all restaurants.

**QuickBite example (from the same notebook).** A new cuisine "lifted AOV
+39%" on 180 orders. One ₹24,000 catering order drove it: the Welch CI was
[−107, +415] (p = 0.25), dropping the top 1% of orders cut the lift to +8.5%
(CI still includes 0), and detecting a ₹40 (10%) lift needs about 463 orders
per group. True lift in the generator: about +4%.

**Detection.**
```python
from redteam.checks.power import compare_means, check_power, outlier_sensitivity

compare_means(baseline, comparison, alpha=0.05) -> MeanDiff
# diff, rel_lift, Welch CI, p_value, ci_includes_zero
check_power(baseline, comparison, min_effect, alpha=0.05, power=0.8) -> PowerCheck
# n_required_per_group vs n_smallest_group -> underpowered
outlier_sensitivity(baseline, comparison, drop_top_share=0.01) -> OutlierCheck
# full vs trimmed result -> fragile
```

**Verdict rule.**
- **UNSUPPORTED** if any of: the CI includes 0, the test is underpowered for
  the pre-agreed minimum effect, or the result is fragile to dropping the top 1%.
- Small-sample problems almost never justify **KILLED**: weak evidence for an
  effect is not evidence of no effect.
- Power is computed for a minimum effect of interest chosen *before* looking
  at results. Never compute "observed power" from the observed effect: it is
  a restatement of the p-value and adds nothing.

**Interview line.** "How big, how precise, and on how many? A +39% lift on
180 orders with one catering order in it is a coin flip with extra steps."

---

## 05 · Seasonality: compare like with like

**Definition.** A before/after comparison where "before" and "after" fall on
different parts of a cycle. Food delivery has a strong weekly cycle, so any
weekend compared with the preceding weekdays shows a "lift", promo or not.

**QuickBite example (`seasonality_festival`).** FEST25 ran Fri 17 – Sun 19 Oct.
Naive read: daily orders +39% vs the preceding Mon–Thu. Against the same
weekdays in the previous 6 weeks: +2.6% (95% prediction interval −0.7% to
+5.9%). True lift in the generator: +2%. Across seeds 1–10 the naive read
ranged from +26% to +41%; it always fell outside the honest interval.

**Detection.**
```python
from redteam.checks.seasonality import same_weekday_lift

same_weekday_lift(daily, treatment_days, n_reference_weeks=6,
                  naive_baseline_days=None) -> SeasonalityCheck
# lift vs the same weekdays in k prior weeks, prediction interval,
# naive_weekday_mismatch, naive_is_artifact
```
Uses several reference weeks, not one: with a single prior weekend the honest
lift swung from −1% to +12% across seeds.

**Verdict rule.**
- **Gate (KILLED):** the naive baseline used different weekdays *and* the
  claimed lift lies outside the same-weekday prediction interval. The claimed
  number is a demonstrated artifact with a named mechanism.
- **UNSUPPORTED:** the baseline is fine, but the same-weekday interval includes 0.
- Note what is killed: the *claimed +39%*. Whether the promo had any small
  effect is a separate question, answered by the honest interval in the report.

**Known limitation.** Steady growth makes older reference weeks smaller,
biasing the lift up by about (k+1)/2 weeks of growth (~1% here).

**Interview line.** "Never compare a promo weekend with the weekdays before
it. Compare it with the same weekdays in previous weeks."

---

<!-- Template for each entry:
## NN · Trap name
- **Definition (3 lines, plain English):**
- **Classic example (with real numbers):**
- **Detection (function signature):**
- **Verdict rule (killed vs unsupported):**
- **Interview line:**
-->
