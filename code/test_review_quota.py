"""Independent quota checks, including decision ties that loss alone cannot identify."""

import csv
from statistics import fmean

import pytest

from review_quota import (
    ALPHAS,
    DEFAULT,
    METRICS,
    OUT,
    PAIRS,
    SOURCE,
    score_panel,
    selection,
)


def test_group_that_flips_an_exact_quota_hit():
    scores = [0.0] * 256
    scores[-1] = 1.0
    scores[2] = DEFAULT
    # Every absent group spoils coalition 2, except group 0 with successor 3.
    scores[3] = DEFAULT
    outcome = selection(scores, DEFAULT)
    assert outcome["pi"] == [0, 0, -1, -1, -1, -1, -1, -1]
    assert len(outcome["pairs"]) == 15
    assert all(d & 3 == 0 for d in outcome["pairs"])
    assert selection(scores, 1.0)["pi"] == [0] * 8
    assert selection(scores, 1.0)["pairs"] == PAIRS


def test_equal_indices_can_come_from_opposite_crossing_patterns():
    constant = [0.7] * 256
    drops = [1.0 if mask.bit_count() % 2 == 0 else 0.0 for mask in range(256)]
    for alpha in ALPHAS:
        for tab, index in [(constant, 0), (drops, -1)]:
            decisions = selection(tab, alpha)
            assert decisions["pi"] == [index] * 8
            assert decisions["pairs"] == PAIRS


def test_unique_pair_and_same_loss_as_uniform():
    # Groups 0 and 1 each destroy a winning singleton. No other group can do so.
    scores = [float(mask & 3 == 0) for mask in range(256)]
    scores[255] = 1.0
    choices = [selection(scores, alpha) for alpha in ALPHAS]
    assert all(q["pairs"] == [3] for q in choices)
    panel = dict(dataset="synthetic", fold=0, regime="pc", choices=choices)
    same = {k: 0.01 for k in METRICS}
    record = dict(
        by_mask={str(d): same for d in PAIRS},
        metrics={name: same for name in ("segment", "minpi", "uniform")},
    )
    for row in score_panel(panel, record):
        assert row["policy_equal_uniform"] == 1
        assert row["tied"] == row["all_28"] == 0


def test_equiprobable_pair_tie_averages():
    scores = [float(mask & 1 == 0) for mask in range(256)]
    scores[-1] = 1.0
    choices = [selection(scores, alpha) for alpha in ALPHAS]
    assert all(len(q["pairs"]) == 7 for q in choices)
    panel = dict(dataset="synthetic", fold=0, regime="pc", choices=choices)
    by_mask = {str(d): {k: d / 256 for k in METRICS} for d in PAIRS}
    selected = fmean(d / 256 for d in PAIRS if d & 1)
    ref = fmean(d / 256 for d in PAIRS)
    metrics = {
        name: {k: val for k in METRICS}
        for name, val in (("minpi", selected), ("segment", 0.0), ("uniform", ref))
    }
    for row in score_panel(panel, dict(by_mask=by_mask, metrics=metrics)):
        assert row["policy"] == selected
        assert row["policy_equal_uniform"] == 0
        assert row["tied"] == 1


@pytest.mark.parametrize("alpha", (0.0, 1.1))
def test_quota_domain(alpha):
    with pytest.raises(ValueError):
        selection([1.0] * 256, alpha)
    with pytest.raises(ValueError):
        selection([0.0] * 256, DEFAULT)


def test_default_paired_results_match_previous_study():
    """Compare paired estimates and task bootstrap intervals, not just means."""
    with (SOURCE / "panel_summary.csv").open(encoding="utf8", newline="") as f:
        old = {
            (r["regime"], r["metric"]): r
            for r in csv.DictReader(f)
            if r["method"] == "minpi"
        }
    with (OUT / "contrasts.csv").open(encoding="utf8", newline="") as f:
        current = {
            (r["regime"], r["metric"]): r
            for r in csv.DictReader(f)
            if float(r["alpha"]) == DEFAULT and r["contrast"] == "segment_minus_quota"
        }
    assert len(current) == 6
    for key, row in current.items():
        for k in ("mean", "se", "lo95", "hi95", "wins", "ties", "losses"):
            ref = old[key]["diff" if k == "mean" else k]
            assert abs(float(ref) - float(row[k])) < 1e-12
