import pandas as pd
import pytest

from redteam.checks.segments import check_segment_reversal


def make(rows):
    """rows: (period, segment, value, count) -> one row per observation."""
    data = [(p, s, v) for p, s, v, k in rows for _ in range(k)]
    return pd.DataFrame(data, columns=["period", "city", "minutes"])


def check(df, **kw):
    kw.setdefault("min_n", 10)
    return check_segment_reversal(df, "minutes", "period", "before", "after", "city", **kw)


# Every city gets slower, but the mix shifts toward the fast city -> overall "faster".
SIMPSON = make([
    ("before", "short", 20, 30), ("before", "long", 40, 70),
    ("after", "short", 21, 60), ("after", "long", 42, 40),
])


def test_classic_simpson_reversal():
    r = check(SIMPSON)
    assert r.overall_baseline == pytest.approx(34.0)
    assert r.overall_comparison == pytest.approx(29.4)
    assert r.overall_change < 0
    assert all(s.change > 0 for s in r.segments)
    assert r.all_reverse and r.flagged
    assert r.n_reversed == r.n_eligible == 2


def test_mix_shares_are_reported():
    short = next(s for s in check(SIMPSON).segments if s.segment == "short")
    assert short.share_baseline == pytest.approx(0.3)
    assert short.share_comparison == pytest.approx(0.6)


def test_no_reversal_when_segments_agree():
    df = make([
        ("before", "short", 22, 50), ("before", "long", 44, 50),
        ("after", "short", 20, 50), ("after", "long", 40, 50),
    ])
    r = check(df)
    assert r.overall_change < 0
    assert not r.flagged and not r.all_reverse


def test_partial_reversal_is_flagged_but_not_all_reverse():
    df = make([
        ("before", "a", 20, 50), ("before", "b", 40, 50),
        ("after", "a", 21, 50), ("after", "b", 30, 50),
    ])
    r = check(df)
    assert r.overall_change < 0
    assert r.flagged and r.n_reversed == 1 and not r.all_reverse


def test_small_segments_cannot_trigger_a_reversal():
    df = make([
        ("before", "big", 30, 200), ("before", "tiny", 30, 5),
        ("after", "big", 25, 200), ("after", "tiny", 35, 5),
    ])
    r = check(df, min_n=100)
    tiny = next(s for s in r.segments if s.segment == "tiny")
    assert not tiny.eligible and not tiny.reverses
    assert not r.flagged


def test_zero_overall_change_is_not_flagged():
    df = make([
        ("before", "a", 10, 50), ("before", "b", 20, 50),
        ("after", "a", 10, 50), ("after", "b", 20, 50),
    ])
    assert not check(df).flagged


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        check_segment_reversal(SIMPSON, "nope", "period", "before", "after", "city")
    with pytest.raises(ValueError):
        check_segment_reversal(SIMPSON, "minutes", "period", "before", "later", "city")
