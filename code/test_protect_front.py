"""Checks for the exploratory front-protection diagnostic."""

from random import Random

import pytest
from protect_front import freeze, score_frozen


def test_scalar_gate_counterexample():
    scores = dict.fromkeys(range(16), 0.65)
    scores.update(
        {
            0: 0.50,
            1: 0.75,
            2: 0.60,
            4: 0.60,
            8: 0.60,
            6: 0.81,
            7: 0.74,
            14: 0.80,
            15: 0.80,
        }
    )
    trial = freeze(scores, 4, 0.005, scores.get)
    assert trial["front"] == [0, 1, 6]
    assert trial["union"] == 7
    d = trial["decisions"]
    assert d["minpi"]["loss"] == pytest.approx(0.0375)
    assert d["minpi"]["kept"] == 14
    assert d["protect"]["kept"] == 15
    assert d["union_only"]["raw"] == 7 and d["union_only"]["kept"] == 15
    for policy in ("protect", "union_only"):
        assert d[policy]["loss"] == d[policy]["raw_loss"] == 0


def test_independent_veto_and_test_masks():
    scores = {m: 0.5 for m in range(8)}
    scores.update({1: 0.9, 2: 0.9, 7: 0.8})
    game = freeze(scores, 3, 0.005, lambda m: 0.9 if m in (1, 7) else 0.5)
    assert game["union"] == 1
    policies = game["decisions"]
    assert policies["minpi"]["kept"] == 7
    assert policies["union_only"]["kept"] == 1
    plan = dict(n=3, epsilon=0.005, **game)
    seen = []

    def score(mask):
        seen.append(mask)
        return float(mask == 7)

    result = score_frozen(plan, score)
    assert set(seen) == {7, 1}
    assert result["policies"]["union_only"]["breach"]


def test_complete_discovery_table_required():
    with pytest.raises(ValueError):
        freeze({0: 0.5, 7: 1.0}, 3, 0.005, lambda _: 1)


def test_protected_masks_preserve_envelope_on_ties_and_clipped_utilities():
    rng = Random(731)
    for n in range(1, 7):
        for _ in range(30):
            scores = {m: rng.choice([-0.1, 0.5, 0.7, 0.95, 1.1]) for m in range(1 << n)}
            scores[(1 << n) - 1] = 1.0
            plan = freeze(scores, n, 0.01, scores.get)
            for method in ("protect", "union_only"):
                d = plan["decisions"][method]
                for m in plan["front"]:
                    assert m & ~d["raw"] == m & ~d["kept"] == 0
                assert d["raw_loss"] == d["loss"] == 0.0
