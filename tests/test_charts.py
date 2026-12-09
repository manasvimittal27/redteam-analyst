import plotly.graph_objects as go
import pytest

from redteam.charts import gauge, kill_chart
from redteam.data.quickbite import Config, make_variant
from redteam.pipeline import connect_frames, run
from redteam.questions import QUESTIONS


@pytest.mark.parametrize("variant", list(QUESTIONS))
def test_kill_chart_title_states_the_verdict(variant):
    con = connect_frames(make_variant(variant, Config())[0])
    insight, j = run(con, QUESTIONS[variant])
    fig = kill_chart(con, insight, j)
    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text.startswith(j.verdict)
    assert len(fig.data) >= 1


def test_gauge():
    fig = gauge(82.5)
    assert fig.data[0].value == 82.5
