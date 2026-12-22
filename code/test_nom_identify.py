"""Exact certificates and cross-checks against the study's segment solver."""

from fractions import Fraction as F

from commitment import assess
from nom_identify import GROUPS, PAIRS, certificate, characterize, table


def test_matching_summary_cannot_recover_nominee():
    data = certificate("matching")
    assert data["summaries"]["optimal_pairs"] == ["12", "34"]
    assert data["summaries"]["minpi"] == {"(0,3/4]": [0] * 4, "(3/4,1]": [0] * 4}
    first = data["by_unique_nominee"][1]
    assert first["complement_scores"] == [1, F(3, 4), F(3, 4), 0, 0, 1]
    assert first["risk"] == [0, F(3, 20), F(3, 20), F(3, 5), F(3, 5), 0]
    assert first["conditional"] == [F(3, 20), F(3, 5), F(3, 5), F(3, 5)]
    assert data["uniform_table_lower"] == data["uniform_nominee_upper"] == F(27, 80)


def test_binary_summary_does_not_include_optimal_pairs():
    data = certificate("binary")
    assert "optimal_pairs" not in data["summaries"]
    assert data["summaries"]["minpi"] == {"(0,1]": [0] * 4}
    for b, row in data["by_unique_nominee"].items():
        assert len(row["optimal_pairs"]) == 3
        assert all(str(b) in pair for pair in row["optimal_pairs"])
        assert row["conditional"] == [0 if i == b else F(3, 5) for i in GROUPS]
    assert data["uniform_table_lower"] == data["uniform_nominee_upper"] == F(9, 20)


def test_study_solver_reproduces_certificates():
    def mask(s):
        return sum(1 << (i - 1) for i in s)

    for family in ("binary", "matching"):
        for b in GROUPS:
            scores = table(family, b)
            row = characterize(scores)
            values = [float(scores[s]) for s in sorted(scores, key=mask)]
            result = assess(values, values)
            for pair, risk in zip(PAIRS, row["risk"], strict=True):
                assert abs(result["risks"][mask(pair)] - risk) < 1e-12
            for k, name in enumerate(("initial", "conditional")):
                for i, cost in enumerate(row[name]):
                    assert abs(result["power"][k][i] + cost) < 1e-12
