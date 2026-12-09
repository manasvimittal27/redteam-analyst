"""Smoke-test the Streamlit app headlessly: every page renders without an exception."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    return at


def test_overview_shows_metrics(app):
    labels = [m.label for m in app.metric]
    assert "Trap recall" in labels and "False-kill rate" in labels


@pytest.mark.parametrize("page", [
    "Courier pay: 'deliveries got 12% faster'",
    "Festival promo: 'orders up 39%'",
    "New cuisine: 'order value up 37%'",
    "Courier pay: a genuine improvement (control)",
])
def test_scenario_page_renders(app, page):
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception
    text = " ".join(m.value for m in app.markdown)
    assert any(v in text for v in ("KILLED", "UNSUPPORTED", "SURVIVES"))
