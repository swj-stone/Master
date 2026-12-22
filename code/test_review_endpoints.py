"""Checks for the fixed-cutpoint endpoint diagnostic and its fallback rule."""

from unittest.mock import patch

import numpy as np

import review_endpoints as audit
from segment import EPS


def test_certificate_requires_every_endpoint_tie():
    limits = {3: (0.0, 0.0), 5: (0.0, 0.4), 6: (0.2, 0.2)}
    assert audit.certify(limits) == ([3, 5], False)
    limits[5] = (0.0, 0.0)
    assert audit.certify(limits) == ([3, 5], True)
    # A unique optimal decision can be certified without a zero-width interval.
    limits[5] = (0.1, 0.4)
    limits[3] = (0.0, 0.05)
    assert audit.certify(limits) == ([3], True)
    limits[3] = (0.0, 0.1 + 2 * EPS)
    assert audit.certify(limits) == ([3], False)


def test_all_equal_can_skip_exact():
    x = np.full((2, 256), 0.5)
    with patch.object(
        audit, "solve_segment", side_effect=AssertionError("no fallback needed")
    ):
        assert audit.fallback(x) == audit.PAIRS


def test_interior_breakpoint_defeats_an_endpoint_tie():
    x = np.zeros((2, 256))
    x[0, 1] = x[1, 2] = 1.0
    x[:, 4] = 0.8
    ep, passed = audit.certify(audit.bounds(*x))
    assert not passed and 4 | 8 in ep
    exact = audit.solve_segment(*x)
    assert exact["risks"][4 | 8] > 0.29
    assert exact["witnesses"][4 | 8] == 0.5
    assert 4 | 8 not in exact["selected"]
    assert audit.fallback(x) == exact["selected"]


def test_dispatch_locks_and_certificate_coverage():
    records = audit.panels()
    assert len(records) == 100
    for key, x, saved in records:
        ep, passed = audit.certify(audit.bounds(*x))
        assert ep == saved["chosen"]["two_views"]
        if passed:
            assert set(ep) <= set(saved["chosen"]["segment"])


def test_timing_summary_uses_nested_medians():
    rows = [
        dict(
            dataset=f"task-{k // 5}",
            fold=k % 5,
            regime=r,
            method="endpoints",
            mean_ms=1000.0 if i == 4 else k,
        )
        for r in ("pc", "random")
        for k in range(50)
        for i in range(5)
    ]
    panels, summary = audit.timing_summary(rows)
    assert len(panels) == 100
    assert [r["median_ms"] for r in summary] == [24.5, 24.5]
