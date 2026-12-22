from math import comb, isclose

import pytest
from game import (
    paths,
    evaluate_game,
    exact_edges,
    edge_masks,
    decision,
    check_witnesses,
    recommendations,
)
from run import exact_plan, search_plan, score_locked


def test_sharing_and_budget():
    for n in (1, 8, 57, 100):
        edges = paths(n, 4, 17)
        assert len(edge_masks(edges)) <= 2 + 4 * (n - 1)
        assert all(len(row) == 4 for row in edges)
        for path in zip(*edges):
            state = 0
            for i in sorted(range(n), key=lambda i: path[i].bit_count()):
                assert path[i] == state
                state |= 1 << i
            assert state == 2**n - 1


def test_a_harmful_feature_can_be_essential():
    scores = {m: float(m in {1, 7}) for m in range(8)}
    g = evaluate_game(scores, exact_edges(3), 0.95, True)
    f = g["features"][2]
    assert f["minpi"] == -1 and f["witness"] == 1
    assert f["permutation_mass"] == 1 / 6 and f["uniform_mass"] == 1 / 4
    assert decision("test", 3, 3, 0.005, scores.get)["kept"] == 7
    check_witnesses(g, lambda m: 1.0)
    assert f["repeats"] is False
    assert f["minpi"] == -1
    assert isclose(f["shapley"], 1 / 6)
    assert isclose(sum(feature["shapley"] for feature in g["features"]), 1.0)


def test_matched_raw_count_and_threshold_inclusivity():
    u = {m: 0.4 for m in range(16)}
    u.update({1: 0.95, 15: 1.0, 3: 0.949})
    g = evaluate_game(u, exact_edges(4), 0.95, True)
    assert [f["minpi"] for f in g["features"]] == [0, -1, -1, -1]
    proposals = list(recommendations(g, True, 22))
    assert all(m.bit_count() == 1 for _, m in proposals)
    assert len([m for tag, m in proposals if tag == "random"]) == comb(4, 3)
    with pytest.raises(ValueError):
        evaluate_game({15: 0.0}, exact_edges(4), 0.95, True)


def test_test_scores_cannot_change_decisions():
    def discovery(m):
        return 0.9 if m in (1, 255) else 0.5

    for plan in [
        exact_plan(discovery, discovery, 8, 0.005),
        search_plan(discovery, discovery, 8, 0.005, 10),
    ]:
        plan.update(n=8, epsilon=0.005)
        available = {255}
        for rec in plan["records"]:
            available.update(r["kept"] for r in rec["decisions"])
            for run in rec.get("searches", []):
                available.update(run["front"])
                assert run["queries"] <= plan["budget"]
        tested = []

        def score(m):
            tested.append(m)
            return 1 - discovery(m)

        a = score_locked(plan, score)
        assert set(tested) == available
        b = score_locked(plan, discovery)
        for left, right in zip(a["records"], b["records"]):
            assert [p["kept"] for p in left["policies"]] == [
                p["kept"] for p in right["policies"]
            ]
            for m, other in zip(left["fronts"], right["fronts"]):
                assert m["scores"].keys() == other["scores"].keys()
