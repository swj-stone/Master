"""Optional score-only acceleration for Icomp's original nested estimators.

In a fresh Python process started from Icomp, select the copied source explicitly::

    import sys
    sys.path[:0] = ["src", "code"]
    from minppi_mofs import nested_estimation as original
    from legacy_fast import estimate_random_checkpoints, estimate_guided_checkpoints

    # view is a fixed CoalitionUtilityView, or any fixed binary game exposing
    # feature_order and is_winning(set_of_feature_names).
    args = (view.feature_order, (2, 5, 10, 25), 42)
    a = estimate_random_checkpoints(original.make_nested_random_schedule(*args), view)
    b = estimate_guided_checkpoints(original.make_nested_guided_schedule(*args),
                                    view, mi_scores=None, correlation_neighbors=None)

Each invocation starts a fresh cache. Keep the data, model and game fixed for
the entire call, including callbacks. Custom mutable games can also expose a
scalar game_version incremented on every change. Never use this adapter for
individual marginal values, trace replay, or baseline estimators that consume
all edges. It preserves checkpoint scores and progress events, but changes
the order and number of utility evaluations. No archived code is patched.
"""

import sys
from pathlib import Path

_SOURCE = (
    Path(__file__).resolve().parents[1] / "src" / "minppi_mofs" / "nested_estimation.py"
)


def _original():
    # Creating either schedule already imports this module. Do not silently
    # import the editable package in Master or alter the caller's import path.
    module = sys.modules.get("minppi_mofs.nested_estimation")
    if module is None or Path(module.__file__).resolve() != _SOURCE:
        raise ImportError("Create schedules from Icomp/src in a fresh Python process")
    return module


def _estimate(estimator, schedule, view, **kwargs):
    if hasattr(view, "call_trace") or hasattr(view, "logical_coalitions"):
        raise TypeError("Tracing views require the original estimator")

    def state():
        return (
            tuple(view.feature_order),
            getattr(view, "threshold", None),
            getattr(view, "alpha", None),
            getattr(view, "_utility", None),
            id(getattr(view, "_cache", None)),
            getattr(view, "game_version", None),
        )

    initial = state()
    wins = {}
    minima = {}

    def check():
        if state() != initial:
            raise RuntimeError("The game changed during checkpoint evaluation")

    def winning(coalition):
        key = frozenset(coalition)
        if key not in wins:
            value = view.is_winning(coalition)
            if value not in (0, 1):
                raise ValueError("is_winning must return a binary value")
            wins[key] = int(value)
        return wins[key]

    class MinimumOnly:
        feature_order = initial[0]

        def eval_marginal(self, coalition, feature):
            # Only the original min reduction sees this bound. If v(S)=0,
            # delta is 0 or +1. It cannot lower a running minimum of 0.
            check()
            before = winning(coalition)
            best = minima.get(feature, 1)
            if best == 0 and before == 0:
                return 0
            delta = winning(coalition | {feature}) - before
            minima[feature] = min(best, delta)
            return delta

    scores = estimator(schedule, MinimumOnly(), **kwargs)
    check()  # Also detect changes by the final progress callback.
    return scores


def estimate_random_checkpoints(schedule, view, *, progress=None):
    """Return all random prefix minima using the archived schedule and loop."""
    return _estimate(
        _original().estimate_random_checkpoints, schedule, view, progress=progress
    )


def estimate_guided_checkpoints(
    schedule, view, *, mi_scores, correlation_neighbors, progress=None
):
    """Return all guided prefix minima using the archived schedule and loop."""
    return _estimate(
        _original().estimate_guided_checkpoints,
        schedule,
        view,
        mi_scores=mi_scores,
        correlation_neighbors=correlation_neighbors,
        progress=progress,
    )
