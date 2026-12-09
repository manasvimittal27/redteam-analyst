import pytest

from redteam.checks.denominator import describe_rate


def test_basic_rate():
    r = describe_rate(3, 100)
    assert r.rate == pytest.approx(0.03)
    assert r.n == 100
    assert r.ci_low < 0.03 < r.ci_high


def test_plus_50_percent_on_tiny_numbers_is_noise():
    before, after = describe_rate(2, 100), describe_rate(3, 100)
    assert after.ci_low < before.ci_high  # intervals overlap -> "+50%" is not evidence


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        describe_rate(5, 0)
    with pytest.raises(ValueError):
        describe_rate(11, 10)
