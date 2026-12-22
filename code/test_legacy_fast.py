"""From Icomp run ../venv/Scripts/python.exe -B code/test_legacy_fast.py -v."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import legacy_fast as fast


class Game:
    def __init__(self, features, value):
        self.feature_order = features
        self.value = value
        self.threshold = 1
        self.calls = []

    def is_winning(self, coalition):
        self.calls.append(frozenset(coalition))
        return self.value(coalition) >= self.threshold

    def eval_marginal(self, coalition, feature):
        return int(self.is_winning(coalition | {feature})) - int(
            self.is_winning(coalition)
        )


class LegacyFastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = Path(__file__).resolve().parents[1] / "src"
        with patch.object(sys, "path", [str(src), *sys.path]):
            from minppi_mofs import nested_estimation
        cls.original = nested_estimation
        assert Path(nested_estimation.__file__).resolve().is_relative_to(src)

    def cases(self, names, budgets, seed):
        yield (
            "random",
            self.original.make_nested_random_schedule(names, budgets, seed),
            {},
        )
        yield (
            "guided",
            self.original.make_nested_guided_schedule(names, budgets, seed),
            {
                "mi_scores": {f: i / len(names) for i, f in enumerate(names)},
                "correlation_neighbors": {
                    f: [names[i - 1]] for i, f in enumerate(names)
                },
            },
        )

    def compare(self, algorithm, schedule, kwargs, value):
        method = f"estimate_{algorithm}_checkpoints"
        base, optimized = (Game(schedule.features, value) for _ in range(2))
        events, new_events = [], []
        expected = getattr(self.original, method)(
            schedule, base, progress=events.append, **kwargs
        )
        actual = getattr(fast, method)(
            schedule, optimized, progress=new_events.append, **kwargs
        )
        self.assertEqual(actual, expected)
        self.assertEqual(events, new_events)
        self.assertLessEqual(set(optimized.calls), set(base.calls))
        self.assertEqual(len(optimized.calls), len(set(optimized.calls)))
        return base.calls, optimized.calls

    def test_all_three_player_binary_games(self):
        names = ("a", "b", "c")
        for case in self.cases(names, (1, 2, 4, 8), 42):
            for bits in range(256):

                def game(s):
                    mask = sum(1 << i for i, f in enumerate(names) if f in s)
                    return (bits >> mask) & 1

                self.compare(*case, game)

    def test_savings_beyond_memoization(self):
        names = tuple(f"x{i}" for i in range(32))
        for case in self.cases(names, (2, 5, 10, 25), 42):
            # A fixed unanimity game exercises the losing-predecessor shortcut.
            base, optimized = self.compare(*case, lambda s: len(s) == len(names))
            self.assertLess(len(optimized), len(set(base)))
            print(
                f"{case[0]}: {len(base)} original calls, {len(set(base))} distinct, "
                f"{len(optimized)} accelerated calls, {len(base) - len(optimized)} saved"
            )

    def test_fresh_cache_and_decisive_feature(self):
        features = ("a", "b", "c")
        view = Game(features, lambda s: "a" in s)
        for algorithm, schedule, kwargs in self.cases(features, (1, 2, 5), 17):
            evaluate = getattr(fast, f"estimate_{algorithm}_checkpoints")
            view.threshold = 1
            self.assertEqual(evaluate(schedule, view, **kwargs)[5]["a"], 1)
            view.threshold = 0
            self.assertEqual(evaluate(schedule, view, **kwargs)[5]["a"], 0)

    def test_game_change_fails_even_at_last_callback(self):
        for algorithm, schedule, kwargs in self.cases(("a", "b"), (1, 2), 17):
            evaluate = getattr(fast, f"estimate_{algorithm}_checkpoints")
            view = Game(schedule.features, lambda s: len(s))

            def change(event):
                if (
                    event.budget == event.max_budget
                    and event.feature_index == event.feature_count
                ):
                    view.threshold = 0

            with self.assertRaisesRegex(RuntimeError, "game changed"):
                evaluate(schedule, view, progress=change, **kwargs)

    def test_rejects_wrong_checkout_and_tracing(self):
        schedule = self.original.make_nested_random_schedule(("a",), (1,), 42)
        game = Game(schedule.features, len)
        with patch.dict(sys.modules, {"minppi_mofs.nested_estimation": None}):
            with self.assertRaises(ImportError):
                fast.estimate_random_checkpoints(schedule, game)
        game.call_trace = []
        with self.assertRaises(TypeError):
            fast.estimate_random_checkpoints(schedule, game)


if __name__ == "__main__":
    unittest.main()
