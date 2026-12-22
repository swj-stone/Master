"""Synthetic-only verification of the independent dispatch audit."""

from collections import Counter
from fractions import Fraction as F
import json
import unittest

import numpy as np

import dispatch_audit as audit
from dispatch_menu import evaluate, freeze


def scores(entries):
    array = np.zeros((2, 256))
    for mask, values in entries.items():
        array[:, mask] = values
    return array


def example():
    return scores({1: (1, 0), 2: (0, 1)})


class DispatchAuditTests(unittest.TestCase):
    def test_winners_at_ties(self):
        # Mask 3 ties the two singletons exactly at t=1/2 and never wins
        # either side. Mask 4 coincides with 2. Mask 5 loses on size.
        lines = {
            1: (F(1), F(0)),
            2: (F(0), F(1)),
            3: (F(1, 2), F(1, 2)),
            4: (F(0), F(1)),
            5: (F(0), F(1)),
            6: (F(1), F(0)),
        }
        self.assertEqual(
            audit.intervals(lines, reversed(list(lines))),
            [(0, F(1, 2), 1), (F(1, 2), 1, 2)],
        )
        self.assertEqual(audit.intervals({3: (1, 1), 4: (1, 1)}, [3, 4]), [(0, 1, 4)])
        endpoint = {1: (F(0), F(1)), 2: (F(1), F(1)), 4: (F(1), F(0))}
        self.assertEqual(audit.intervals(endpoint, [1, 2, 4]), [(0, 1, 2)])

    def test_left_supremum_and_fixed_menu_can_do_better(self):
        # The left limit just before .5 incurs half a unit of regret at
        # every positive budget. At exactly .5 we use the right-hand model.
        test = scores({1: (1, 0), 2: (1, 1)})
        result, witness, _ = audit.stress(example(), test)
        d = 192
        self.assertAlmostEqual(result[d]["policy"], 0.4875)
        self.assertAlmostEqual(result[d]["fixed"], 0)
        self.assertAlmostEqual(result[d]["mid"], 0)
        self.assertAlmostEqual(result[d]["oracle"], 0)
        self.assertEqual(max(witness[d], key=lambda p: p[2])[:2], (0.5, "left"))

    def test_right_midpoint_and_fixed_menu_can_do_worse(self):
        test = scores({1: (1, 1), 2: (0, 1)})
        result, witness, _ = audit.stress(example(), test)
        d = 192
        self.assertAlmostEqual(result[d]["policy"], 0.4875)
        self.assertAlmostEqual(result[d]["fixed"], 0.975)
        self.assertAlmostEqual(result[d]["mid"], 0.4875)
        self.assertEqual(max(witness[d], key=lambda p: p[2])[:2], (0.5, "right"))

    def test_simultaneous_switch_is_one_event(self):
        validation = scores({1: (0.5, 0), 2: (0, 0.5), 5: (1, 0), 6: (0, 1)})
        row = audit.menus(validation)[192]
        self.assertEqual(len(row), 2)
        self.assertEqual(row[0][2], (0, 1) + (5,) * 7)
        self.assertEqual(row[1][2], (0, 2) + (6,) * 7)

    def test_reference_against_stack_on_random_and_tied_scores(self):
        rng = np.random.default_rng(819228)
        for digits in (0, 1, 15):
            x, y = rng.random((2, 2, 256)).round(digits)
            result, _, locked = audit.stress(x, y)
            plan = freeze(*x)
            observed = evaluate(plan, *y)
            for d in audit.PAIRS:
                self.assertEqual(
                    plan[d],
                    [
                        [t.numerator, t.denominator, list(ids[:7])]
                        for t, _, ids in locked[d]
                    ],
                )
                for key in ("policy", "fixed", "mid", "start", "end"):
                    self.assertAlmostEqual(
                        result[d][key], observed[d][key], delta=audit.EPS
                    )

    def test_decision_and_outcome_schema(self):
        # Generate a fresh fixture in memory, without consulting study records.
        from dispatch_study import decide, external

        rng = np.random.default_rng(21)

        def source():
            x, y = rng.uniform(0.1, 1, (2, 256)).round(2)
            return dict(first=x.tolist(), second=y.tolist())

        validation, test = source(), source()
        plan = json.loads(json.dumps(decide(validation)))
        observed = json.loads(json.dumps(external(plan, validation, test)))
        stats = Counter()
        audit.check_game(
            audit.table(validation), audit.table(test), plan, observed, stats, {}
        )
        self.assertEqual(stats["menus"], 28)
        self.assertEqual(stats["backup_choices"], 7)
        self.assertEqual(stats["metric_policy"], 11)
        observed["backup"]["p1"]["oracle"] += 1e-5
        with self.assertRaises(ValueError):
            audit.check_game(
                audit.table(validation),
                audit.table(test),
                plan,
                observed,
                Counter(),
                {},
            )

    def test_complete_coincidence_and_tampering(self):
        validation = np.full((2, 256), 0.5)
        test = scores({1: (1, 1)})
        # Coincident lines all select the empty model. Every validation
        # rule ties all deletions, and deleting 1 also loses the oracle.
        choices = {
            k: list(audit.PAIRS)
            for k in (
                "minpi",
                "min_delta",
                "shapley",
                "banzhaf",
                "joint",
                "two_views",
                "coupled",
                "segment",
                "single",
                "uniform",
                "robust_banzhaf",
            )
        }
        plan = {"chosen": choices}
        out = {
            "by_mask": {
                str(d): dict(
                    policy=0.975,
                    mid=0.975,
                    fixed=0.975,
                    oracle=0.975 if d & 1 else 0.0,
                    t=1.0,
                    side="left",
                )
                for d in audit.PAIRS
            }
        }
        audit.check_game(validation, test, plan, out, Counter(), {})
        for field, bad in (
            ("policy", 0.974),
            ("t", 0.5),
            ("side", "right"),
            ("oracle", 0.0),
        ):
            damaged = json.loads(json.dumps(out))
            damaged["by_mask"]["3"][field] = bad
            with self.assertRaises(ValueError):
                audit.check_game(validation, test, plan, damaged, Counter(), {})
        choices["robust_banzhaf"] = [3]
        with self.assertRaises(ValueError):
            audit.check_game(validation, test, plan, out, Counter(), {})


if __name__ == "__main__":
    unittest.main()
