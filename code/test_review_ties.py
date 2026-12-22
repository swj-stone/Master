"""Independent checks for nomination restrictions and external cost averaging."""

from collections import defaultdict
import json
from statistics import fmean
import unittest

import review_ties as rt


def tied(x, candidates):
    smallest = min(x[i] for i in candidates)
    return [i for i in candidates if x[i] <= smallest + 1e-12]


class TieChecks(unittest.TestCase):
    def test_uniform_when_all_tied(self):
        scores = rt.profile(dict.fromkeys(rt.MASKS, 0.25))
        actions = rt.nominate(dict(**scores, banzhaf=[0.0] * 8))
        self.assertTrue(all(a == list(range(8)) for a in actions.values()))
        self.assertEqual(rt.outside(actions)["outside_probability"], 0)

    def test_local_cutoff_and_fractional_mass(self):
        choices = rt.nominate(
            dict(
                p0=[0.0, 1e-12, 1.1e-12] + [1.0] * 5,
                p1=[1.0, 0.0, 0.0] + [1.0] * 5,
                banzhaf=[0.1, 0.1 + 0.9e-12] + [0.0] * 6,
                mean=[1.0, 2.0] + [0.0] * 6,
            )
        )
        self.assertEqual(choices["p0"], [0, 1])
        self.assertEqual(choices["p0_p1"], [1])
        self.assertEqual(choices["p0_banzhaf"], [0, 1])
        self.assertEqual(choices["p0_mean"], [0])
        self.assertEqual(rt.outside(choices)["outside_probability"], 0.5)

    def test_forced_cost_conditions_on_first_withdrawal(self):
        costs = dict.fromkeys(rt.MASKS, 0.75)
        costs[3] = 0.0
        costs[5] = 0.5
        scores = rt.profile(costs)
        self.assertEqual(rt.argmin(scores["p0"]), [0, 1])
        self.assertEqual(scores["p1"][0], 0.0)
        self.assertEqual(scores["p1"][1], 0.25)
        self.assertEqual(scores["p1"][2], 0.75)
        self.assertAlmostEqual(scores["mean"][1], 0.25 / 7)

    @unittest.skipUnless(
        (rt.DEST / "audit.json").exists(), "run review_ties.py report first"
    )
    def test_reproduce_all_new_nominees_and_costs(self):
        audit = json.loads((rt.DEST / "audit.json").read_bytes())
        for name, checksum in audit["outputs"].items():
            self.assertEqual(rt.digest(rt.DEST / name), checksum)
        records = json.loads((rt.DEST / "lock.json").read_bytes())["nominations"]
        by_key = {(r["design"], r["task"], r["fold"]): r["choices"] for r in records}
        results = {
            (r["design"], r["task"], int(r["fold"]), r["metric"]): r
            for r in rt.rows(rt.DEST / "folds.csv")
        }

        def verify(key, scores, external):
            original = by_key[key]
            for name in ("banzhaf", "p1", "mean"):
                selected = tied(scores[name], original["p0"])
                method = "p0_" + name
                self.assertEqual(selected, original[method])
                for m, values in external.items():
                    value = fmean(values[i] for i in selected)
                    self.assertAlmostEqual(
                        value, float(results[*key, m][method]), places=12
                    )

        # Original simulation profiles already include all validation criteria
        # and external worst-case costs for each of the eight groups.
        data = defaultdict(dict)
        for row in rt.rows(rt.SRC / "simulation/profiles.csv"):
            data[row["design"], row["seed"], 0][int(row["group"])] = row
        self.assertEqual(len(data), 1000)
        for key, groups in data.items():

            def columns(names):
                return {m: [float(groups[i][m]) for i in range(8)] for m in names}

            verify(key, columns(("p1", "banzhaf", "mean")), columns(rt.METRICS))

        for file in (rt.SRC / "decisions").glob("*.json"):
            archived = json.loads(file.read_bytes())
            val = json.loads((rt.SRC / "validation" / file.name).read_bytes())
            test = json.loads((rt.SRC / "outcomes" / file.name).read_bytes())
            for g in rt.REAL:
                key = g, archived["dataset"], archived["fold"]
                models = val["regimes"][g]
                mid = [
                    (a + b) / 2
                    for a, b in zip(models["first"], models["second"], strict=True)
                ]
                bz = [
                    fmean(mid[d | bit] - mid[d] for d in range(256) if not d & bit)
                    for bit in (1 << i for i in range(8))
                ]
                risks = {int(k): v for k, v in archived["regimes"][g]["risks"].items()}
                best = [
                    min(v for k, v in risks.items() if k & (1 << i)) for i in range(8)
                ]
                costs = [
                    [risks[(1 << i) | (1 << h)] - best[h] for h in range(8) if h != i]
                    for i in range(8)
                ]
                scores = dict(
                    banzhaf=bz, p1=list(map(max, costs)), mean=list(map(fmean, costs))
                )
                ext = test["regimes"][g]["stability"]
                verify(
                    key,
                    scores,
                    {
                        m: ext["oracle" if m == "opportunity" else m]["costs"]
                        for m in rt.METRICS
                    },
                )
        self.assertEqual(len(results), 3300)
