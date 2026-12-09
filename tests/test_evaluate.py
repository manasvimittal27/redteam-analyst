from redteam.evaluate import _parse_seeds, evaluate, metrics, to_markdown


def test_harness_scores_every_case():
    results = evaluate(range(1, 3))
    m = metrics(results)
    assert m["n_cases"] == 8 and m["n_trap_cases"] == 6 and m["n_control_cases"] == 2
    assert 0 <= m["trap_recall"] <= 1 and 0 <= m["false_kill_rate"] <= 1
    assert sum(m["confusion"].values()) == 8


def test_report_carries_its_own_caveats():
    results = evaluate([1])
    md = to_markdown(results, metrics(results), [1])
    assert "design-set results, not held-out" in md
    assert "Synthetic data" in md


def test_parse_seeds():
    assert list(_parse_seeds("3-5")) == [3, 4, 5]
    assert list(_parse_seeds("7")) == [7]
