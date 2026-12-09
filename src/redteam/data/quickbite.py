"""QuickBite: a seeded, fictional food-delivery marketplace with planted traps.

Base reality
    6 cities (3 short-trip, 3 long-trip), ~600 restaurants, 20k customers and
    one year of orders with weekday seasonality, steady growth, skewed order
    values and city-specific delivery times.

Variants
    Each variant is the base reality plus exactly one injected distortion, so
    the true effect is known. The truth is returned separately as a
    ground-truth dict and must never be passed to the pipeline: only the
    evaluation harness reads it.

Synthetic data: QuickBite is fictional. Every number here is generated.
"""

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- reference data

CITIES = pd.DataFrame(
    [
        # city,       trip_type, base_minutes, sd_minutes, order_share
        ("Arcadia",    "short",  22.0, 4.0, 0.10),
        ("Brookfield", "short",  21.0, 4.0, 0.10),
        ("Corran",     "short",  23.0, 4.0, 0.10),
        ("Calder",     "long",   41.0, 6.0, 0.24),
        ("Dunmore",    "long",   40.0, 6.0, 0.23),
        ("Eastvale",   "long",   42.0, 6.0, 0.23),
    ],
    columns=["city", "trip_type", "base_minutes", "sd_minutes", "order_share"],
)

# Monday=0 ... Sunday=6. Weekends are busy: Fri-Sun average ~1.28x Mon-Thu.
WEEKDAY_FACTOR = np.array([1.00, 0.98, 1.00, 1.02, 1.20, 1.38, 1.27])

CUISINES = ["North Indian", "South Indian", "Chinese", "Pizza", "Biryani", "Burgers", "Desserts", "Healthy"]
CUISINE_WEIGHTS = [0.20, 0.15, 0.15, 0.12, 0.14, 0.10, 0.08, 0.06]

WEEKEND_EXTRA_MINUTES = 1.5  # weekend traffic


@dataclass(frozen=True)
class Config:
    seed: int = 42
    start: str = "2025-01-01"
    days: int = 365
    orders_per_day: float = 300.0  # at the start of the year, on a Monday
    annual_growth: float = 0.15
    n_restaurants: int = 600
    n_customers: int = 20_000
    mean_order_value: float = 400.0  # rupees
    order_value_sigma: float = 0.5   # lognormal shape: right-skewed baskets


# ----------------------------------------------------------------------------- base tables

def _restaurants(rng: np.random.Generator, cfg: Config) -> pd.DataFrame:
    city = rng.choice(CITIES["city"], size=cfg.n_restaurants, p=CITIES["order_share"])
    return pd.DataFrame({
        "restaurant_id": np.arange(1, cfg.n_restaurants + 1),
        "city": city,
        "cuisine": rng.choice(CUISINES, size=cfg.n_restaurants, p=CUISINE_WEIGHTS),
        "price_level": np.exp(rng.normal(0, 0.25, cfg.n_restaurants)).round(3),  # multiplies order value
        "opened_on": pd.Timestamp(cfg.start) - pd.to_timedelta(rng.integers(30, 2000, cfg.n_restaurants), unit="D"),
    })


def _customers(rng: np.random.Generator, cfg: Config) -> pd.DataFrame:
    return pd.DataFrame({
        "customer_id": np.arange(1, cfg.n_customers + 1),
        "home_city": rng.choice(CITIES["city"], size=cfg.n_customers, p=CITIES["order_share"]),
        "signup_date": pd.Timestamp(cfg.start) - pd.to_timedelta(rng.integers(0, 900, cfg.n_customers), unit="D"),
    })


def _order_values(rng, n, mean, sigma, price_level):
    mu = np.log(mean) - sigma**2 / 2  # so the lognormal's mean is `mean`
    return (rng.lognormal(mu, sigma, n) * price_level).round(2)


SharesFn = Callable[[pd.DatetimeIndex], np.ndarray]  # dates -> (n_dates, n_cities) city shares


def _orders(rng, cfg, restaurants, customers, shares_fn: SharesFn | None = None) -> pd.DataFrame:
    dates = pd.date_range(cfg.start, periods=cfg.days, freq="D")
    t = np.arange(cfg.days) / 365
    expected = cfg.orders_per_day * WEEKDAY_FACTOR[dates.day_of_week] * (1 + cfg.annual_growth) ** t
    counts = rng.poisson(expected)
    order_dates = np.repeat(dates.values, counts)

    base_shares = CITIES["order_share"].to_numpy()
    shares = shares_fn(dates) if shares_fn else np.tile(base_shares, (cfg.days, 1))
    day_idx = np.repeat(np.arange(cfg.days), counts)
    # sample a city per order from that day's shares (inverse-CDF on a uniform draw)
    cum = shares.cumsum(axis=1)[day_idx]
    city_idx = (rng.random(len(day_idx))[:, None] > cum).sum(axis=1).clip(0, len(CITIES) - 1)
    city = CITIES["city"].to_numpy()[city_idx]

    n = len(order_dates)
    restaurant_id = np.empty(n, dtype=np.int64)
    customer_id = np.empty(n, dtype=np.int64)
    for c in CITIES["city"]:
        mask = city == c
        restaurant_id[mask] = rng.choice(restaurants.loc[restaurants["city"] == c, "restaurant_id"], mask.sum())
        customer_id[mask] = rng.choice(customers.loc[customers["home_city"] == c, "customer_id"], mask.sum())

    rest = restaurants.set_index("restaurant_id").loc[restaurant_id]
    weekend = pd.DatetimeIndex(order_dates).day_of_week >= 5
    minutes = (
        CITIES["base_minutes"].to_numpy()[city_idx]
        + WEEKEND_EXTRA_MINUTES * weekend
        + rng.normal(0, 1, n) * CITIES["sd_minutes"].to_numpy()[city_idx]
    ).clip(10, None)  # a delivery can't beat the 10-minute prep floor

    orders = pd.DataFrame({
        "order_date": pd.DatetimeIndex(order_dates),
        "city": city,
        "restaurant_id": restaurant_id,
        "customer_id": customer_id,
        "cuisine": rest["cuisine"].to_numpy(),
        "order_value": _order_values(rng, n, cfg.mean_order_value, cfg.order_value_sigma, rest["price_level"].to_numpy()),
        "delivery_minutes": minutes.round(1),
        "promo_code": pd.Series([None] * n, dtype="object"),
    })
    return orders


def _finalize(orders: pd.DataFrame) -> pd.DataFrame:
    orders = orders.sort_values(["order_date", "city", "restaurant_id"], kind="stable").reset_index(drop=True)
    orders.insert(0, "order_id", np.arange(1, len(orders) + 1))
    return orders


def build_base(cfg: Config = Config()) -> dict[str, pd.DataFrame]:
    """The marketplace with no planted trap."""
    rng = np.random.default_rng(cfg.seed)
    restaurants = _restaurants(rng, cfg)
    customers = _customers(rng, cfg)
    orders = _orders(rng, cfg, restaurants, customers)
    return {"cities": CITIES.copy(), "restaurants": restaurants, "customers": customers, "orders": _finalize(orders)}


# ----------------------------------------------------------------------------- variants

SWITCH_DATE = pd.Timestamp("2025-07-01")  # courier-pay change


def _shift_shares(short_share_after: float) -> SharesFn:
    """City shares that jump at SWITCH_DATE so short-trip cities get `short_share_after` of orders."""
    base = CITIES["order_share"].to_numpy()
    is_short = (CITIES["trip_type"] == "short").to_numpy()
    after = base.copy()
    after[is_short] = base[is_short] / base[is_short].sum() * short_share_after
    after[~is_short] = base[~is_short] / base[~is_short].sum() * (1 - short_share_after)

    def fn(dates):
        return np.where((dates >= SWITCH_DATE)[:, None], after, base)
    return fn


def simpson_courier_pay(cfg: Config = Config()):
    """New courier pay from 1 July makes EVERY city slower (+1 min short-trip, +2 min long-trip),
    while seasonal demand moves orders toward short-trip cities (30% -> 60%).
    Naive read: "the new pay made deliveries faster". Truth: it made them slower."""
    rng = np.random.default_rng(cfg.seed)
    restaurants, customers = _restaurants(rng, cfg), _customers(rng, cfg)
    orders = _orders(rng, cfg, restaurants, customers, shares_fn=_shift_shares(0.60))
    after = orders["order_date"] >= SWITCH_DATE
    trip = orders["city"].map(CITIES.set_index("city")["trip_type"])
    true_slowdown = {"short": 1.0, "long": 2.0}
    orders.loc[after, "delivery_minutes"] += trip[after].map(true_slowdown).to_numpy()
    orders = _finalize(orders)

    before_mean = orders.loc[orders["order_date"] < SWITCH_DATE, "delivery_minutes"].mean()
    after_mean = orders.loc[orders["order_date"] >= SWITCH_DATE, "delivery_minutes"].mean()
    truth = {
        "trap": "simpson",
        "question": "Did the new courier pay (from 2025-07-01) make deliveries faster?",
        "true_effect": "slower in every city: +1.0 min in short-trip cities, +2.0 min in long-trip cities",
        "true_effect_minutes_by_trip_type": true_slowdown,
        "naive_overall_change_pct": round(float(after_mean / before_mean - 1) * 100, 2),
        "mechanism": "short-trip share of orders rises from 30% to 60% at the same date (seasonal demand, not caused by pay)",
        "segment_role": "confounder",
        "expected_verdict": "KILLED",
    }
    return {"cities": CITIES.copy(), "restaurants": restaurants, "customers": customers, "orders": orders}, truth


def genuine_courier_improvement(cfg: Config = Config()):
    """Control case: the new pay genuinely cuts delivery time 5% in every city, with no mix shift.
    A good skeptic must let this SURVIVE (it measures the false-kill rate)."""
    rng = np.random.default_rng(cfg.seed)
    restaurants, customers = _restaurants(rng, cfg), _customers(rng, cfg)
    orders = _orders(rng, cfg, restaurants, customers)
    after = orders["order_date"] >= SWITCH_DATE
    orders.loc[after, "delivery_minutes"] = (orders.loc[after, "delivery_minutes"] * 0.95).clip(lower=10).round(1)
    orders = _finalize(orders)
    truth = {
        "trap": "none",
        "question": "Did the new courier pay (from 2025-07-01) make deliveries faster?",
        "true_effect": "faster in every city: -5% delivery time",
        "true_effect_pct": -5.0,
        "expected_verdict": "SURVIVES",
    }
    return {"cities": CITIES.copy(), "restaurants": restaurants, "customers": customers, "orders": orders}, truth


FESTIVAL_DAYS = pd.date_range("2025-10-17", "2025-10-19")      # Fri-Sun
NAIVE_BASELINE_DAYS = pd.date_range("2025-10-13", "2025-10-16")  # the Mon-Thu before


def seasonality_festival(cfg: Config = Config()):
    """A festival promo runs Fri-Sun and truly adds only +2% orders.
    Naive read compares it with the preceding Mon-Thu and "finds" +30-40%: that's just the weekend."""
    rng = np.random.default_rng(cfg.seed)
    restaurants, customers = _restaurants(rng, cfg), _customers(rng, cfg)
    orders = _orders(rng, cfg, restaurants, customers)
    on_promo = orders["order_date"].isin(FESTIVAL_DAYS)
    extra = orders[on_promo].sample(frac=0.02, random_state=cfg.seed)  # the true +2% incremental orders
    orders = pd.concat([orders, extra], ignore_index=True)
    orders.loc[orders["order_date"].isin(FESTIVAL_DAYS), "promo_code"] = "FEST25"
    orders = _finalize(orders)

    daily = orders.groupby("order_date").size()
    naive = daily[FESTIVAL_DAYS].mean() / daily[NAIVE_BASELINE_DAYS].mean() - 1
    truth = {
        "trap": "seasonality",
        "question": "Did the FEST25 promo (2025-10-17 to 2025-10-19) lift daily orders?",
        "true_effect": "+2% orders on promo days",
        "true_effect_pct": 2.0,
        "naive_lift_pct_vs_prior_mon_thu": round(float(naive) * 100, 2),
        "mechanism": "promo ran Fri-Sun; weekends always have ~28% more orders than Mon-Thu",
        "expected_verdict": "KILLED",
        "verdict_reason": "the claimed lift is an artifact of comparing weekends with weekdays; "
                          "the honest same-weekday lift is small (true +2%)",
    }
    return {"cities": CITIES.copy(), "restaurants": restaurants, "customers": customers, "orders": orders}, truth


NEW_CUISINE_DAYS = pd.date_range("2025-12-29", "2025-12-31")


def small_sample_new_cuisine(cfg: Config = Config()):
    """A new cuisine (Poke) launches for the last 3 days of the year: 180 orders whose typical value
    is truly only +4% higher, plus one Rs 24,000 corporate catering order.
    Naive read: "Poke lifts average order value ~+40%"."""
    rng = np.random.default_rng(cfg.seed)
    restaurants, customers = _restaurants(rng, cfg), _customers(rng, cfg)
    orders = _orders(rng, cfg, restaurants, customers)

    n_new, n_rest = 180, 8
    new_rest = pd.DataFrame({
        "restaurant_id": np.arange(cfg.n_restaurants + 1, cfg.n_restaurants + 1 + n_rest),
        "city": rng.choice(CITIES["city"], n_rest, p=CITIES["order_share"]),
        "cuisine": "Poke",
        "price_level": 1.0,
        "opened_on": NEW_CUISINE_DAYS[0],
    })
    restaurants = pd.concat([restaurants, new_rest], ignore_index=True)
    rid = rng.choice(new_rest["restaurant_id"], n_new)
    rcity = new_rest.set_index("restaurant_id").loc[rid, "city"].to_numpy()
    cust = np.array([rng.choice(customers.loc[customers["home_city"] == c, "customer_id"]) for c in rcity])
    values = _order_values(rng, n_new - 1, cfg.mean_order_value * 1.04, cfg.order_value_sigma, 1.0)
    values = np.append(values, 24_000.0)  # the catering order
    city_minutes = CITIES.set_index("city").loc[rcity]
    poke = pd.DataFrame({
        "order_date": rng.choice(NEW_CUISINE_DAYS, n_new),
        "city": rcity,
        "restaurant_id": rid,
        "customer_id": cust,
        "cuisine": "Poke",
        "order_value": values,
        "delivery_minutes": (city_minutes["base_minutes"].to_numpy()
                             + rng.normal(0, 1, n_new) * city_minutes["sd_minutes"].to_numpy()).clip(10, None).round(1),
        "promo_code": pd.Series([None] * n_new, dtype="object"),
    })
    orders = _finalize(pd.concat([orders, poke], ignore_index=True))

    window = orders["order_date"].isin(NEW_CUISINE_DAYS)
    is_poke = orders["cuisine"] == "Poke"
    naive = orders.loc[window & is_poke, "order_value"].mean() / orders.loc[window & ~is_poke, "order_value"].mean() - 1
    truth = {
        "trap": "small_sample",
        "question": "Does the new Poke cuisine (launched 2025-12-29) raise average order value?",
        "true_effect": "+4% typical order value; one Rs 24,000 catering order",
        "true_effect_pct": 4.0,
        "naive_aov_lift_pct": round(float(naive) * 100, 2),
        "n_new_cuisine_orders": n_new,
        "expected_verdict": "UNSUPPORTED",
    }
    return {"cities": CITIES.copy(), "restaurants": restaurants, "customers": customers, "orders": orders}, truth


VARIANTS = {
    "simpson_courier_pay": simpson_courier_pay,
    "seasonality_festival": seasonality_festival,
    "small_sample_new_cuisine": small_sample_new_cuisine,
    "genuine_courier_improvement": genuine_courier_improvement,
}


def make_variant(name: str, cfg: Config = Config()):
    """Return (tables, ground_truth) for a named variant."""
    if name not in VARIANTS:
        raise ValueError(f"unknown variant {name!r}; choose from {sorted(VARIANTS)}")
    tables, truth = VARIANTS[name](cfg)
    truth = {"variant": name, "config": asdict(cfg), **truth}
    return tables, truth
