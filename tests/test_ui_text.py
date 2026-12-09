import pytest

from redteam.data.quickbite import Config, make_variant
from redteam.pipeline import connect_frames, run
from redteam.questions import QUESTIONS
from redteam.ui.text import explanation, one_line_reason


@pytest.fixture(scope="module")
def cases():
    return {v: run(connect_frames(make_variant(v, Config())[0]), q) for v, q in QUESTIONS.items()}


def test_simpson_reason_and_explanation_name_the_mix_shift(cases):
    insight, j = cases["simpson_courier_pay"]
    assert one_line_reason(insight, j) == "Opposite in 6 of 6 city segments"
    text = explanation(insight, j)
    assert "rose in all 6 city segments" in text
    assert "Arcadia" in text and "Brookfield" in text and "Corran" in text   # the short-trip cities
    assert "Calder" not in text


def test_seasonality_explanation_gives_honest_lift(cases):
    insight, j = cases["seasonality_festival"]
    assert one_line_reason(insight, j).startswith("Same-weekday lift is only +2.")
    assert "not +39%" in explanation(insight, j)


def test_unsupported_explains_all_three_weaknesses(cases):
    insight, j = cases["small_sample_new_cuisine"]
    assert "without the top 1%" in one_line_reason(insight, j).lower() or "top 1%" in one_line_reason(insight, j)
    text = explanation(insight, j)
    assert "could be real" in text and "includes zero" in text and "too few" in text


def test_survivor_is_described_as_robust(cases):
    insight, j = cases["genuine_courier_improvement"]
    assert one_line_reason(insight, j) == "Holds in all 6 city segments"
    assert explanation(insight, j).startswith("Average delivery time fell 5%")
