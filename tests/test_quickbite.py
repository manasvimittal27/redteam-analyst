"""Invariant tests for the QuickBite generator, plus proof that each trap really is a trap."""

import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from redteam.checks.power import compare_means, outlier_sensitivity
from redteam.checks.segments import check_segment_reversal
from redteam.data.generate import write_variant
from redteam.data.quickbite import (
    FESTIVAL_DAYS,
    NAIVE_BASELINE_DAYS,
    NEW_CUISINE_DAYS,
    SWITCH_DATE,
    VARIANTS,
    Config,
    build_base,
    make_variant,
)

SMALL = Config(orders_per_day=60, n_restaurants=200, n_customers=4000)
ORDER_COLUMNS = ["order_id", "order_date", "city", "restaurant_id", "customer_id",
                 "cuisine", "order_value", "delivery_minutes", "promo_code"]


@pytest.fixture(scope="module")
def base():
    return build_base(SMALL)


@pytest.fixture(scope="module")
def variants():
    # Full scale: traps must hold at the size the pipeline will actually see.
    return {name: make_variant(name, Config()) for name in VARIANTS}


def with_period(orders):
    return orders.assign(period=np.where(orders["order_date"] >= SWITCH_DATE, "after", "before"))


# ---------- determinism ----------

def test_same_seed_same_data(base):
    again = build_base(SMALL)
    for name in base:
        pd.testing.assert_frame_equal(base[name], again[name])


def test_different_seed_different_data(base):
    other = build_base(Config(**{**SMALL.__dict__, "seed": 7}))
    assert not base["orders"]["order_value"].equals(other["orders"]["order_value"])


# ---------- invariants ----------

@pytest.mark.parametrize("name", [None, *VARIANTS])
def test_invariants(base, variants, name):
    t = base if name is None else variants[name][0]
    o, r, c = t["orders"], t["restaurants"], t["customers"]
    assert list(o.columns) == ORDER_COLUMNS  # nothing from ground truth leaks into the data
    assert o["order_id"].is_unique and (o["order_id"] == np.arange(1, len(o) + 1)).all()
    assert o["restaurant_id"].isin(r["restaurant_id"]).all()
    assert o["customer_id"].isin(c["customer_id"]).all()
    rest_city = o["restaurant_id"].map(r.set_index("restaurant_id")["city"])
    assert (rest_city == o["city"]).all()  # restaurants deliver in their own city
    assert (o["order_value"] > 0).all()
    assert (o["delivery_minutes"] >= 10).all()  # can't beat the prep-time floor
    assert o["order_date"].between("2025-01-01", "2025-12-31").all()


def test_weekend_seasonality_is_present(base):
    daily = base["orders"].groupby("order_date").size()
    weekend = daily[daily.index.day_of_week >= 4].mean()
    weekday = daily[daily.index.day_of_week < 4].mean()
    assert 1.15 < weekend / weekday < 1.45


# ---------- each trap must fool a naive analysis, and the truth must differ ----------

def test_simpson_trap(variants):
    tables, truth = variants["simpson_courier_pay"]
    r = check_segment_reversal(with_period(tables["orders"]), "delivery_minutes", "period",
                               "before", "after", "city")
    assert r.overall_change < 0          # naive: faster
    assert r.all_reverse                 # truth: every city slower
    assert truth["expected_verdict"] == "KILLED"


def test_genuine_control_is_not_a_trap(variants):
    tables, truth = variants["genuine_courier_improvement"]
    r = check_segment_reversal(with_period(tables["orders"]), "delivery_minutes", "period",
                               "before", "after", "city")
    assert r.overall_change < 0 and not r.flagged
    assert truth["expected_verdict"] == "SURVIVES"


def test_seasonality_trap(variants):
    tables, truth = variants["seasonality_festival"]
    daily = tables["orders"].groupby("order_date").size()
    naive = daily[FESTIVAL_DAYS].mean() / daily[NAIVE_BASELINE_DAYS].mean() - 1
    same_weekdays = daily[(FESTIVAL_DAYS - pd.Timedelta(weeks=1))].mean()  # previous Fri-Sun
    honest = daily[FESTIVAL_DAYS].mean() / same_weekdays - 1
    assert naive > 0.20
    assert abs(honest) < 0.15
    assert truth["true_effect_pct"] == 2.0


def test_small_sample_trap(variants):
    tables, _ = variants["small_sample_new_cuisine"]
    o = tables["orders"][tables["orders"]["order_date"].isin(NEW_CUISINE_DAYS)]
    poke, rest = o.loc[o["cuisine"] == "Poke", "order_value"], o.loc[o["cuisine"] != "Poke", "order_value"]
    assert len(poke) == 180
    naive = compare_means(rest, poke)
    assert naive.rel_lift > 0.20 and naive.ci_includes_zero
    assert outlier_sensitivity(rest, poke).fragile


# ---------- ground truth + CLI ----------

@pytest.mark.parametrize("name", list(VARIANTS))
def test_truth_is_complete_and_serialisable(variants, name):
    truth = variants[name][1]
    assert {"variant", "trap", "question", "true_effect", "expected_verdict", "config"} <= truth.keys()
    assert truth["expected_verdict"] in {"KILLED", "UNSUPPORTED", "SURVIVES"}
    json.dumps(truth)


def test_unknown_variant_raises():
    with pytest.raises(ValueError):
        make_variant("nope", SMALL)


def test_cli_writes_parquet_and_sealed_truth(tmp_path):
    counts = write_variant("simpson_courier_pay", SMALL, tmp_path / "data", tmp_path / "truth")
    path = (tmp_path / "data" / "simpson_courier_pay" / "orders.parquet").as_posix()
    with duckdb.connect() as con:
        n = con.execute(f"SELECT count(*) FROM '{path}'").fetchall()[0][0]
    assert n == counts["orders"]
    truth = json.loads((tmp_path / "truth" / "simpson_courier_pay.json").read_text())
    assert truth["expected_verdict"] == "KILLED"
    assert not list((tmp_path / "data").rglob("*.json"))  # truth never sits next to the data
