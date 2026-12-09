"""Smoke-test the Streamlit app headlessly: every page of the navigation renders without an exception."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
CASE_PAGES = {
    "views/courier_pay.py": "KILLED",
    "views/festival_promo.py": "KILLED",
    "views/new_cuisine.py": "UNSUPPORTED",
    "views/control.py": "SURVIVES",
}


def _content(at) -> list[str]:
    """Markdown elements, excluding the injected CSS block."""
    return [m.value for m in at.markdown if not m.value.lstrip().startswith("<style>")]


def _text(at) -> str:
    return " ".join(_content(at))


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    return at


def test_overview_has_hero_cards_and_metrics(app):
    text = _text(app)
    assert "kill" in text and "Four claims." in text
    assert sum("rt-card-claim" in v for v in _content(app)) == 4
    assert {"Trap recall", "False-kill rate"} <= {m.label for m in app.metric}
    assert "design-set results" in text


def test_killed_claims_are_struck_through_on_overview(app):
    struck = [v for v in _content(app) if "rt-struck" in v]
    assert len(struck) == 2   # courier pay + festival promo


@pytest.mark.parametrize("page,verdict", CASE_PAGES.items())
def test_case_page_leads_with_the_verdict(app, page, verdict):
    app.switch_page(page).run()
    assert not app.exception
    text = _text(app)
    assert f">{verdict}<" in text                    # the verdict badge
    assert "The attacks" in text and "What would change my mind" in text
    assert "Synthetic data" in " ".join(c.value for c in app.caption)


def test_every_view_file_is_registered():
    assert {p.name for p in (ROOT / "views").glob("*.py")} == \
           {Path(p).name for p in CASE_PAGES} | {"overview.py"}


def test_seed_change_regenerates_data(app):
    app.switch_page("views/courier_pay.py").run()
    app.number_input(key="seed").set_value(7).run()
    assert not app.exception
    assert ">KILLED<" in _text(app)     # verdict holds on a different dataset


def test_hero_button_opens_the_simpson_case():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.button[0].click().run()
    assert not at.exception
    text = _text(at)
    assert ">KILLED<" in text and "12% lower" in text


def test_not_applicable_check_is_labelled_as_such(app):
    app.switch_page("views/new_cuisine.py").run()
    text = _text(app)
    assert "Not applicable" in text
    assert "rt-chart-title" in text          # chart title rendered as wrappable text
