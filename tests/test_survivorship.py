import pytest

from redteam.checks.survivorship import check_missing_cohort, survivorship_gap


# ---------- check_missing_cohort ----------

def test_flags_large_missing_share():
    audit = check_missing_cohort(range(100), range(60))
    assert audit.cohort_size == 100
    assert audit.present == 60
    assert audit.missing == 40
    assert audit.missing_share == pytest.approx(0.40)
    assert audit.flagged


def test_complete_cohort_is_not_flagged():
    audit = check_missing_cohort(range(100), range(100))
    assert audit.missing == 0
    assert not audit.flagged


def test_small_loss_under_threshold_is_not_flagged():
    audit = check_missing_cohort(range(100), range(97))  # 3% missing, threshold 5%
    assert not audit.flagged


def test_ids_outside_cohort_are_flagged():
    audit = check_missing_cohort(range(100), range(10, 110))  # 10 missing, 10 new
    assert audit.unexpected == 10
    assert audit.flagged


def test_duplicate_ids_count_once():
    audit = check_missing_cohort([1, 1, 2, 3], [1, 2, 2])
    assert audit.cohort_size == 3
    assert audit.present == 2


def test_rejects_empty_cohort_and_bad_threshold():
    with pytest.raises(ValueError):
        check_missing_cohort([], [1])
    with pytest.raises(ValueError):
        check_missing_cohort([1], [1], max_missing_share=1.5)


# ---------- survivorship_gap ----------

def test_gap_when_weakest_drop_out():
    gap = survivorship_gap([1, 2, 3, 4, 5], [False, False, True, True, True])
    assert gap.mean_survivors == pytest.approx(4.0)
    assert gap.mean_full == pytest.approx(3.0)
    assert gap.gap == pytest.approx(1.0)
    assert (gap.n_full, gap.n_survivors) == (5, 3)


def test_no_gap_when_everyone_survives():
    gap = survivorship_gap([1, 2, 3], [True, True, True])
    assert gap.gap == pytest.approx(0.0)


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        survivorship_gap([1, 2], [True])
    with pytest.raises(ValueError):
        survivorship_gap([], [])
    with pytest.raises(ValueError):
        survivorship_gap([1, 2], [False, False])
