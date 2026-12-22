"""Generalized validation-locked menus, Delete/Choose decomposition, and r=2 / r=3 rule evaluators.

Extends `code/dispatch_menu.py` and `code/review_decomposition.py` from hardcoded r=2
to arbitrary (n, r), while preserving 100% mathematical equivalence at r=2.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import comb, fsum, isfinite
from pathlib import Path
from statistics import fmean
import sys
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from box_regret import solve as solve_box  # noqa: E402
from cohort_bound import bounds as endpoint_bounds  # noqa: E402
from commitment import profile as commitment_profile  # noqa: E402
from fronts import hv as compute_hv  # noqa: E402
from game import evaluate_game, exact_edges  # noqa: E402
import ref_risk  # noqa: E402
from segment import EPS, _layout, solve_segment  # noqa: E402

# 8 core rules for Main Table 1 + 3 additional baselines for Appendix Full Table
CORE_UPSTREAM_RULES = (
    "segment",
    "two_views",
    "joint",
    "coupled",
    "banzhaf",
    "robust_banzhaf",
    "shapley",
    "minpi",
)
APPENDIX_UPSTREAM_RULES = (
    "min_delta",
    "single",
    "uniform",
)
ALL_UPSTREAM_RULES = CORE_UPSTREAM_RULES + APPENDIX_UPSTREAM_RULES

RULE_LABELS = {
    "segment": "Segment",
    "two_views": "Endpoints",
    "joint": "Center",
    "coupled": "Box",
    "banzhaf": "Banzhaf",
    "robust_banzhaf": "Robust Banzhaf",
    "shapley": "Shapley",
    "minpi": "Threshold MinPI",
    "min_delta": "Min. marginal",
    "single": "Singleton",
    "uniform": "Uniform",
}

CORE_NOMINATION_METHODS = ("initial", "restricted", "all", "mean", "center")
ALL_NOMINATION_METHODS = CORE_NOMINATION_METHODS + (
    "banzhaf_tie",
    "banzhaf",
    "single",
    "uniform",
)

NOMINATION_LABELS = {
    "initial": "Initial",
    "restricted": "Restricted",
    "all": "All",
    "mean": "Mean",
    "center": "Center",
    "banzhaf_tie": "Banzhaf tie-break",
    "banzhaf": "Banzhaf",
    "single": "Singleton",
    "uniform": "Uniform",
}


def _check_tables(a: Any, b: Any, n: int = 8) -> np.ndarray:
    x = np.clip(np.asarray([a, b], dtype=np.float64), 0.0, 1.0)
    if x.shape != (2, 1 << n) or not np.isfinite(x).all():
        raise ValueError(f"Expected two finite complete tables of length {1 << n}")
    return x


def _envelope_switches(
    order: list[int], vals: list[tuple[int, int]], budget: int
) -> list[tuple[Fraction, int]]:
    chain: list[tuple[int, int, Fraction, int]] = []
    for m in order:
        if m.bit_count() > budget:
            continue
        x, y = vals[m]
        if chain and (x == chain[-1][0] or y <= chain[-1][1]):
            continue
        start = Fraction(0)
        while chain:
            a, b, prev, _ = chain[-1]
            start = Fraction(a - x, (a - x) + (y - b))
            if start > prev:
                break
            chain.pop()
        chain.append((x, y, start if chain else Fraction(0), m))
    return [(t, m) for _, _, t, m in chain]


def freeze_menus(a: Any, b: Any, n: int = 8, r: int = 2) -> dict[int, list[list[Any]]]:
    """Freeze piecewise-constant validation model menus for all deletions in D_r."""
    size = 1 << n
    k_budgets = n - r + 1  # budgets 0, 1, ..., n - r
    raw = _check_tables(a, b, n).tolist()
    ratios = [x.as_integer_ratio() for row in raw for x in row]
    scale = max(den for _, den in ratios)
    scaled = [num * (scale // den) for num, den in ratios]
    vals = list(zip(scaled[:size], scaled[size:]))
    full_order = sorted(
        range(size), key=lambda i: (-vals[i][0], -vals[i][1], i.bit_count(), i)
    )
    actions = _layout(n, r)[0]
    output: dict[int, list[list[Any]]] = {}
    for d in actions:
        order = [m for m in full_order if not (m & d)]
        switches: dict[Fraction, list[tuple[int, int]]] = {}
        for j in range(k_budgets):
            for t, m in _envelope_switches(order, vals, j):
                switches.setdefault(t, []).append((j, m))
        active = [0] * k_budgets
        policy = []
        for t, updates in sorted(switches.items()):
            for j, m in updates:
                active[j] = m
            policy.append([t.numerator, t.denominator, active.copy()])
        output[d] = policy
    return output


def evaluate_menus_fast(
    menus: dict[Any, Any],
    test_a: Any,
    test_b: Any,
    n: int = 8,
    r: int = 2,
) -> dict[int, dict[str, Any]]:
    """Fast vectorized evaluation of Locked (L = Delete + Choose), Fixed, and Midpoint losses."""
    x, y = _check_tables(test_a, test_b, n)
    ds, masks, starts, weights = _layout(n, r)
    cases: list[tuple[float, list[int], str, bool]] = []
    offsets: list[tuple[int, int]] = []
    for d in ds:
        steps = menus[d] if d in menus else menus[str(d)]
        chosen_mid = None
        start = len(cases)
        val_knots = {(num, den) for num, den, _ in steps}
        for i, (num, den, models) in enumerate(steps):
            lo = num / den
            if i + 1 < len(steps):
                n_hi, d_hi = steps[i + 1][0], steps[i + 1][1]
                hi = n_hi / d_hi
                left_only = (n_hi < d_hi) and ((n_hi, d_hi) in val_knots)
            else:
                hi = 1.0
                left_only = False
            if 2 * num <= den:
                chosen_mid = models
            cases.append((lo, models, "right", False))
            cases.append((hi, models, "left", left_only))
        assert chosen_mid is not None
        offsets.append((start, len(cases)))
        cases.extend(
            [
                (0.0, chosen_mid, "fixed", False),
                (1.0, chosen_mid, "fixed", False),
                (0.5, chosen_mid, "mid", False),
            ]
        )

    ts, model_lists, sides, left_flags = zip(*cases)
    times, inv_ids = np.unique(ts, return_inverse=True)
    grid = (1.0 - times[:, None]) * x + times[:, None] * y

    # Attainable envelopes per deletion d at every unique time t
    n_times = len(times)
    phi_all = np.empty((n_times, len(ds)), dtype=np.float64)
    chunk = max(1, 256)
    for pos in range(0, n_times, chunk):
        block = grid[pos : pos + chunk]
        layers = np.maximum.reduceat(block[:, masks], starts, axis=2)
        phi_all[pos : pos + len(block)] = (
            np.maximum.accumulate(layers, axis=2) * weights
        ).sum(axis=2)
    oracle_gv = phi_all.max(axis=1)

    models_arr = np.asarray(model_lists, dtype=np.intp)
    deployed = (grid[inv_ids[:, None], models_arr] * weights).sum(axis=1)
    total_loss = oracle_gv[inv_ids] - deployed

    oracle_rv = solve_segment(x, y, n=n, r=r)["risks"]

    out: dict[int, dict[str, Any]] = {}
    for idx_d, (d, (lo, hi)) in enumerate(zip(ds, offsets, strict=True)):
        seg_losses = total_loss[lo:hi]
        max_loss = float(seg_losses.max())
        # Break ties by earliest t, then deployed side (not left_only), then right before left
        candidates = [
            pos
            for pos in range(lo, hi)
            if total_loss[pos] >= max_loss - 1e-13
        ]
        witness = min(
            candidates,
            key=lambda pos: (ts[pos], left_flags[pos], sides[pos] == "left"),
        )
        t_idx = inv_ids[witness]
        phi_b = float(phi_all[t_idx, idx_d])
        gv_t = float(oracle_gv[t_idx])
        hb_t = float(deployed[witness])
        del_comp = max(0.0, gv_t - phi_b)
        cho_comp = max(0.0, phi_b - hb_t)
        policy = del_comp + cho_comp
        fixed = float(total_loss[hi : hi + 2].max())
        mid = float(total_loss[hi + 2])
        if not (isfinite(policy) and -1e-11 <= mid <= min(policy, fixed) + 1e-11):
            raise ArithmeticError(f"Invalid budget menu evaluation for mask {d}")
        out[d] = dict(
            policy=float(policy),
            delete=float(del_comp),
            choose=float(cho_comp),
            oracle=float(oracle_rv[d]),
            fixed=fixed,
            mid=mid,
            t=float(ts[witness]),
            side=sides[witness],
            start=float(total_loss[lo]),
            end=float(total_loss[hi - 1]),
        )
    return out


def decompose_menus_exact(
    val_a: Any,
    val_b: Any,
    tst_a: Any,
    tst_b: Any,
    menus: dict[Any, Any],
    n: int = 8,
    r: int = 2,
) -> tuple[dict[int, dict[str, Any]], float]:
    """Exact rational Fraction verification of L = Delete + Choose and Theorem 5 bound."""
    va, vb = _check_tables(val_a, val_b, n).tolist()
    ta, tb = _check_tables(tst_a, tst_b, n).tolist()
    size = 1 << n
    k_budgets = n - r + 1
    # Integer weights scaled by 10 * n: w_j = 1/n -> 10 for j < n-r, and w_{n-r} = r/n + 0.1 -> 10*r + n
    int_weights = (10,) * (n - r) + (10 * r + n,)
    weight_denom = 10 * n
    w_pos = Fraction(sum(int_weights[1:]), weight_denom)

    ds = _layout(n, r)[0]
    feasible = {
        d: [(s, min(n - r, s.bit_count())) for s in range(size) if not (s & d)]
        for d in ds
    }

    def make_evaluator(left_arr: list[float], right_arr: list[float]):
        fracs = [Fraction(v) for v in left_arr + right_arr]
        scale = max(v.denominator for v in fracs)
        raw = [int(v * scale) for v in fracs]

        @lru_cache(maxsize=None)
        def at(t: Fraction):
            num, den = t.numerator, t.denominator
            line = [
                (den - num) * lx + num * rx
                for lx, rx in zip(raw[:size], raw[size:], strict=True)
            ]
            best = {}
            for d, feas in feasible.items():
                layer = [0] * k_budgets
                for mask, b_slot in feas:
                    if line[mask] > layer[b_slot]:
                        layer[b_slot] = line[mask]
                for b_slot in range(1, k_budgets):
                    if layer[b_slot - 1] > layer[b_slot]:
                        layer[b_slot] = layer[b_slot - 1]
                best[d] = sum(v * w for v, w in zip(layer, int_weights, strict=True))
            return line, best, max(best.values()), weight_denom * scale * den

        return at

    delta = max(abs(Fraction(u) - Fraction(v)) for u, v in zip(va + vb, ta + tb))
    test_menus = freeze_menus(ta, tb, n=n, r=r)
    at_tst = make_evaluator(ta, tb)
    at_val = make_evaluator(va, vb)

    fast_eval = evaluate_menus_fast(menus, ta, tb, n=n, r=r)
    results: dict[int, dict[str, Any]] = {}

    for d in ds:
        m_steps = menus[d] if d in menus else menus[str(d)]
        val_map = {Fraction(i, j): ids for i, j, ids in m_steps}
        tst_map = {Fraction(i, j): ids for i, j, ids in test_menus[d]}
        nodes = sorted(val_map.keys() | tst_map.keys() | {Fraction(1)})

        trials = []
        active = val_map[Fraction(0)]
        for lo, hi in zip(nodes, nodes[1:]):
            if lo in val_map:
                active = val_map[lo]
            for t_pt, side in ((lo, "right"), (hi, "left")):
                line, best, winner, denom = at_tst(t_pt)
                dep = sum(w * line[s] for w, s in zip(int_weights, active, strict=True))
                del_f = Fraction(winner - best[d], denom)
                cho_f = Fraction(best[d] - dep, denom)
                tot_f = del_f + cho_f
                assert del_f >= 0 and cho_f >= 0
                left_only = side == "left" and t_pt < 1 and t_pt in val_map
                trials.append((tot_f, t_pt, left_only, side, del_f, cho_f))

        max_tot = max(z[0] for z in trials)
        assert (
            max(z[0] for z in trials if z[1] in val_map or z[1] == 1) == max_tot
        ), "Theorem 5 boundary maximum check failed"
        worst = [z for z in trials if z[0] == max_tot]
        loss_f, t_f, _, side, del_f, cho_f = min(
            worst, key=lambda z: (z[1], z[2], z[3] == "left")
        )

        # Validation risk check against Theorem 5 perturbation bound |L(B) - R_u(B)| <= 2 * W * delta
        val_trials = []
        val_nodes = sorted(val_map.keys() | {Fraction(1)})
        v_active = val_map[Fraction(0)]
        for lo, hi in zip(val_nodes, val_nodes[1:]):
            if lo in val_map:
                v_active = val_map[lo]
            for t_pt in (lo, hi):
                line, best, winner, denom = at_val(t_pt)
                dep = sum(
                    w * line[s] for w, s in zip(int_weights, v_active, strict=True)
                )
                val_trials.append(Fraction(winner - dep, denom))
        val_loss_f = max(val_trials)
        assert abs(val_loss_f - loss_f) <= 2 * w_pos * delta

        row = dict(fast_eval[d])
        assert abs(row["policy"] - float(loss_f)) <= 1e-11
        row.update(
            policy=float(loss_f),
            delete=float(del_f),
            choose=float(cho_f),
            validation=float(val_loss_f),
            t=float(t_f),
            side=side,
        )
        results[d] = row

    at_tst.cache_clear()
    at_val.cache_clear()
    return results, float(delta)


def _winners(scores: dict[int, float]) -> list[int]:
    lo = min(scores.values())
    return sorted(k for k, v in scores.items() if v <= lo + EPS)


def _banzhaf_values(table: list[float] | np.ndarray, n: int = 8) -> list[float]:
    denom = 1 << (n - 1)
    size = 1 << n
    out = []
    for i in range(n):
        bit = 1 << i
        out.append(
            fsum(table[m | bit] - table[m] for m in range(size) if not (m & bit))
            / denom
        )
    return out


def _fixed_table_risks(
    table: list[float] | np.ndarray, n: int = 8, r: int = 2
) -> dict[int, float]:
    actions = _layout(n, r)[0]
    size = 1 << n
    vals = {
        d: compute_hv({m: float(table[m]) for m in range(size) if not (d & m)}, n)
        for d in actions
    }
    best = max(vals.values())
    return {d: best - v for d, v in vals.items()}


def select_upstream_rules(
    val_a: Any, val_b: Any, n: int = 8, r: int = 2
) -> dict[str, Any]:
    """Compute validation decisions, menus, endpoint certificates, and solver timings."""
    a, b = _check_tables(val_a, val_b, n).tolist()
    mid = [0.5 * (u + v) for u, v in zip(a, b)]
    actions = _layout(n, r)[0]
    bits = [1 << i for i in range(n)]

    t0 = perf_counter()
    ep_bounds = endpoint_bounds(a, b, n=n, r=r)
    ep_ms = (perf_counter() - t0) * 1000.0

    t0 = perf_counter()
    seg = solve_segment(a, b, n=n, r=r)
    seg_ms = (perf_counter() - t0) * 1000.0

    t0 = perf_counter()
    prof = commitment_profile(seg["risks"], n, r)
    idx_ms = (perf_counter() - t0) * 1000.0

    r1_risks = solve_segment(a, b, n=n, r=1)["risks"]
    box = solve_box(
        {s: (min(x, y), max(x, y)) for s, (x, y) in enumerate(zip(a, b))},
        n,
        r=r,
        engine="linear",
    )

    # Game-theoretic indices on midpoint table
    if mid[(1 << n) - 1] > 0:
        g_rows = evaluate_game(dict(enumerate(mid)), exact_edges(n), 0.95, True)[
            "features"
        ]
        minpi_vec = [row["minpi"] for row in g_rows]
        min_delta_vec = [row["min_delta"] for row in g_rows]
        shapley_vec = [row["shapley"] for row in g_rows]
        banzhaf_vec = [row["banzhaf"] for row in g_rows]
    else:
        minpi_vec = [0.0] * n
        min_delta_vec = [0.0] * n
        shapley_vec = [0.0] * n
        banzhaf_vec = _banzhaf_values(mid, n)

    def rank_choose(vec: list[float]) -> list[int]:
        return _winners(
            {d: fsum(vec[i] for i, bit in enumerate(bits) if d & bit) for d in actions}
        )

    # Robust Banzhaf: worst excess of summed Banzhaf over cheapest action at endpoints t in {0, 1}
    rb_excess = []
    for end_tab in (a, b):
        bv = _banzhaf_values(end_tab, n)
        sc = {d: fsum(bv[i] for i, bit in enumerate(bits) if d & bit) for d in actions}
        lo = min(sc.values())
        rb_excess.append({d: s - lo for d, s in sc.items()})
    rb_choice = _winners({d: max(e[d] for e in rb_excess) for d in actions})

    ep_lower = {d: ep_bounds[d][0] for d in actions}
    ep_upper = {d: ep_bounds[d][1] for d in actions}
    ep_winners = _winners(ep_lower)
    certified = int(
        all(
            ep_upper[d] <= min(ep_lower[c] for c in actions if c != d) + EPS
            for d in ep_winners
        )
    )
    interior_raises = sum(seg["risks"][d] > ep_lower[d] + EPS for d in actions)
    changed_opt = int(ep_winners != sorted(seg["selected"]))

    chosen = {
        "segment": sorted(seg["selected"]),
        "two_views": ep_winners,
        "joint": _winners(_fixed_table_risks(mid, n=n, r=r)),
        "coupled": sorted(box["selected"]),
        "banzhaf": rank_choose(banzhaf_vec),
        "robust_banzhaf": rb_choice,
        "shapley": rank_choose(shapley_vec),
        "minpi": rank_choose(minpi_vec),
        "min_delta": rank_choose(min_delta_vec),
        "single": rank_choose([r1_risks[bit] for bit in bits]),
        "uniform": list(actions),
    }
    assert set(chosen) == set(ALL_UPSTREAM_RULES)

    menus = freeze_menus(a, b, n=n, r=r)
    val_menu_eval = evaluate_menus_fast(menus, a, b, n=n, r=r)
    assert max(abs(val_menu_eval[d]["policy"] - seg["risks"][d]) for d in actions) < 1e-11

    return dict(
        chosen=chosen,
        risks=seg["risks"],
        witnesses=seg["witnesses"],
        power=prof["power"],
        singleton=r1_risks,
        menus=menus,
        certificate=dict(
            endpoints_ms=ep_ms,
            segment_ms=seg_ms,
            index_ms=idx_ms,
            interior_raises=int(interior_raises),
            total_actions=len(actions),
            changed_optimal=changed_opt,
            certified_panel=certified,
        ),
    )


def share_curve_losses(
    menus: dict[Any, Any],
    chosen: dict[str, list[int]],
    test_a: Any,
    test_b: Any,
    rules: tuple[str, ...] = ("segment", "joint", "banzhaf"),
    n_points: int = 201,
    n: int = 8,
    r: int = 2,
) -> dict[str, np.ndarray]:
    """Evaluate locked menu loss at `n_points` equally spaced shares t in [0, 1]."""
    x, y = _check_tables(test_a, test_b, n)
    _, masks, starts, weights = _layout(n, r)
    shares = np.linspace(0.0, 1.0, n_points)
    out = {m: np.zeros(n_points, dtype=np.float64) for m in rules}

    for idx_t, t in enumerate(shares):
        v = (1.0 - t) * x + t * y
        layers = np.maximum.reduceat(v[masks], starts, axis=1)
        bench = float((np.maximum.accumulate(layers, axis=1) @ weights).max())
        for m in rules:
            losses = []
            for d in chosen[m]:
                steps = menus[d] if d in menus else menus[str(d)]
                if idx_t == n_points - 1:
                    # At t = 1 use left limit (the final menu piece)
                    win = steps[-1][2]
                else:
                    # Right-continuous rule: active piece with num / den <= t
                    # Using exact rational check against (idx_t / (n_points - 1))
                    denom_grid = n_points - 1
                    win = next(
                        ids
                        for num, den, ids in reversed(steps)
                        if num * denom_grid <= idx_t * den
                    )
                losses.append(bench - float(v[win] @ weights))
            out[m][idx_t] = float(np.mean(losses))
    return out


def r2_nomination_profile(risks: dict[int, float], n: int = 8) -> dict[str, Any]:
    """Compute initial cost -P_i^{(0)}, worst conditional cost C_i = -P_i^{(1)}, mean cost, and worst h."""
    bits = [1 << i for i in range(n)]
    mat = np.full((n, n), np.inf, dtype=np.float64)
    for i in range(n):
        for h in range(i + 1, n):
            val = float(risks[bits[i] | bits[h]])
            mat[i, h] = mat[h, i] = val
    m_vec = mat.min(axis=1)  # m_h = min_{q != h} R_{qh}
    r_star = float(m_vec.min())
    p0_cost = m_vec - r_star  # -P_i^{(0)}

    # Row h = external withdrawal, column i = advance nominee: excess = R_{ih} - m_h
    excess = mat - m_vec[:, None]
    np.fill_diagonal(excess, -np.inf)
    p1_cost = excess.max(axis=0)  # C_i = max_{h != i} (R_{ih} - m_h)
    worst_h = [
        [h for h in range(n) if h != i and excess[h, i] >= p1_cost[i] - EPS]
        for i in range(n)
    ]
    np.fill_diagonal(excess, 0.0)
    mean_cost = excess.sum(axis=0) / (n - 1)

    I_set = [i for i in range(n) if p0_cost[i] <= EPS]
    outside_I = [i for i in range(n) if i not in I_set]
    c_I = float(min(p1_cost[i] for i in I_set))
    g_val = float(min(p0_cost[i] for i in outside_I)) if outside_I else float("inf")

    return dict(
        r_star=r_star,
        m=m_vec.tolist(),
        p0=p0_cost.tolist(),
        p1=p1_cost.tolist(),
        mean=mean_cost.tolist(),
        worst_h=worst_h,
        I_set=I_set,
        c_I=c_I,
        g=g_val,
        certified_g_ge_cI=int(g_val >= c_I - EPS),
        strict_g_lt_cI=int(g_val < c_I - EPS),
    )


def _argmin_subset(values: list[float], allowed: list[int] | range) -> list[int]:
    lo = min(values[i] for i in allowed)
    return [i for i in allowed if values[i] <= lo + EPS]


def select_r2_nominees(
    val_a: Any,
    val_b: Any,
    val_risks: dict[int, float],
    singleton_risks: dict[int, float] | None = None,
    n: int = 8,
) -> dict[str, Any]:
    """Lock all r=2 advance nomination rules and Section 5 certificate diagnostics on validation."""
    a, b = _check_tables(val_a, val_b, n).tolist()
    mid = [0.5 * (u + v) for u, v in zip(a, b)]
    prof = r2_nomination_profile(val_risks, n=n)
    center_prof = r2_nomination_profile(_fixed_table_risks(mid, n=n, r=2), n=n)
    bz = _banzhaf_values(mid, n=n)
    if singleton_risks is None:
        singleton_risks = solve_segment(a, b, n=n, r=1)["risks"]
    single_vec = [float(singleton_risks[1 << i]) for i in range(n)]

    I_set = prof["I_set"]
    nominees = {
        "initial": list(I_set),
        "restricted": _argmin_subset(prof["p1"], I_set),
        "all": _argmin_subset(prof["p1"], range(n)),
        "mean": _argmin_subset(prof["mean"], range(n)),
        "center": _argmin_subset(center_prof["p1"], range(n)),
        "banzhaf_tie": _argmin_subset(bz, I_set),
        "banzhaf": _argmin_subset(bz, range(n)),
        "single": _argmin_subset(single_vec, range(n)),
        "uniform": list(range(n)),
    }
    outside_mass = len(set(nominees["all"]) - set(I_set)) / len(nominees["all"])
    return dict(
        nominees=nominees,
        profile=prof,
        outside_mass=float(outside_mass),
        picked_outside_I=int(outside_mass > 0.0),
    )


def score_r2_nominees(
    nominees: dict[str, list[int]],
    test_risks_by_metric: dict[str, dict[int, float]],
    n: int = 8,
) -> dict[str, dict[str, float]]:
    """Score locked validation nominees on test risk matrices (Rv, Fixed, L)."""
    out: dict[str, dict[str, float]] = {}
    for metric, rmap in test_risks_by_metric.items():
        c_vec = r2_nomination_profile(rmap, n=n)["p1"]
        out[metric] = {
            method: float(fmean(c_vec[i] for i in picks))
            for method, picks in nominees.items()
        }
    return out


def evaluate_target_H(
    val_a: Any,
    val_b: Any,
    tst_a: Any,
    tst_b: Any,
    menus: dict[Any, Any],
    g_all_nominees: list[int],
    n: int = 8,
) -> dict[str, Any]:
    """Compare G-All vs. H-All when the reference plan must also lose h (Supplement I)."""
    va, vb = _check_tables(val_a, val_b, n)
    ta, tb = _check_tables(tst_a, tst_b, n)

    val_h = ref_risk.segment(va, vb, n=n)
    h_val_costs = ref_risk.costs(val_h, reference="restricted")["p1"]
    h_all_nominees = _argmin_subset(h_val_costs, range(n))
    changed = int(sorted(h_all_nominees) != sorted(g_all_nominees))

    tst_rv = ref_risk.segment(ta, tb, n=n)
    tst_l = ref_risk.locked(menus, ta, tb)

    out: dict[str, Any] = {
        "changed_nominee_set": changed,
        "g_all_nominees": g_all_nominees,
        "h_all_nominees": h_all_nominees,
    }
    for label, res in (("Rv", tst_rv), ("L", tst_l)):
        c_h = ref_risk.costs(res, reference="restricted")["p1"]
        g_score = float(fmean(c_h[i] for i in g_all_nominees))
        h_score = float(fmean(c_h[i] for i in h_all_nominees))
        out[f"G_all_on_H_{label}"] = g_score
        out[f"H_all_on_H_{label}"] = h_score
        out[f"H_minus_G_{label}"] = h_score - g_score
    return out


def r3_profile_and_costs(risks_r3: dict[int, float], n: int = 8) -> dict[str, Any]:
    """Extract -P_i^{(0)}, -P_i^{(1)}, -P_i^{(2)} and mean conditional costs at r=3."""
    prof = commitment_profile(risks_r3, n, 3)
    # prof["power"][k][i] == P_i^{(k)} <= 0, so cost is -P_i^{(k)} >= 0
    c0 = [-float(x) for x in prof["power"][0]]
    c1 = [-float(x) for x in prof["power"][1]]
    c2 = [-float(x) for x in prof["power"][2]]

    # Theorem 1 monotonicity check: 0 <= -P_i^{(0)} <= -P_i^{(1)} <= -P_i^{(2)}
    for i in range(n):
        if not (-EPS <= c0[i] <= c1[i] + EPS and c1[i] <= c2[i] + EPS):
            raise ArithmeticError(
                f"Theorem 1 monotonicity violated at group {i}: {c0[i]}, {c1[i]}, {c2[i]}"
            )

    # Mean conditional costs over all 7 singleton withdrawals (k=1) and all 21 pair withdrawals (k=2)
    marginals = prof["marginals"]
    mean_k1 = []
    mean_k2 = []
    for i in range(n):
        k1_losses = [
            -float(marginals[1 << h][i]) for h in range(n) if h != i
        ]
        k2_losses = [
            -float(marginals[(1 << h1) | (1 << h2)][i])
            for h1, h2 in combinations([h for h in range(n) if h != i], 2)
        ]
        mean_k1.append(float(fmean(k1_losses)))
        mean_k2.append(float(fmean(k2_losses)))

    I_set = [i for i in range(n) if c0[i] <= EPS]
    return dict(
        c0=c0,
        c1=c1,
        c2=c2,
        mean_k1=mean_k1,
        mean_k2=mean_k2,
        I_set=I_set,
        strict_jump_01=sum(c1[i] > c0[i] + EPS for i in range(n)),
        strict_jump_12=sum(c2[i] > c1[i] + EPS for i in range(n)),
    )


def evaluate_r3_panel(
    val_a: Any,
    val_b: Any,
    tst_a: Any,
    tst_b: Any,
    n: int = 8,
) -> dict[str, Any]:
    """Zero-fitting-cost r=3 multi-step evaluation across Rv, Fixed, and L."""
    va, vb = _check_tables(val_a, val_b, n).tolist()
    ta, tb = _check_tables(tst_a, tst_b, n).tolist()
    mid = [0.5 * (u + v) for u, v in zip(va, vb)]

    val_seg3 = solve_segment(va, vb, n=n, r=3)
    val_prof3 = r3_profile_and_costs(val_seg3["risks"], n=n)
    mid_prof3 = r3_profile_and_costs(_fixed_table_risks(mid, n=n, r=3), n=n)
    menus3 = freeze_menus(va, vb, n=n, r=3)

    I3 = val_prof3["I_set"]
    # Stage k=2 nominees (naming 1 group before 2 external withdrawals)
    nom_k2 = {
        "initial": list(I3),
        "restricted": _argmin_subset(val_prof3["c2"], I3),
        "all": _argmin_subset(val_prof3["c2"], range(n)),
        "mean": _argmin_subset(val_prof3["mean_k2"], range(n)),
        "center": _argmin_subset(mid_prof3["c2"], range(n)),
        "step1_proxy": _argmin_subset(val_prof3["c1"], range(n)),
    }
    # Stage k=1 nominees (naming 1 group before 1 external withdrawal under total budget r=3)
    nom_k1 = {
        "initial": list(I3),
        "restricted": _argmin_subset(val_prof3["c1"], I3),
        "all": _argmin_subset(val_prof3["c1"], range(n)),
        "mean": _argmin_subset(val_prof3["mean_k1"], range(n)),
        "center": _argmin_subset(mid_prof3["c1"], range(n)),
    }

    tst_eval3 = evaluate_menus_fast(menus3, ta, tb, n=n, r=3)
    tst_matrices = {
        "Rv": {d: row["oracle"] for d, row in tst_eval3.items()},
        "Fixed": {d: row["fixed"] for d, row in tst_eval3.items()},
        "L": {d: row["policy"] for d, row in tst_eval3.items()},
    }

    scores_k2: dict[str, dict[str, float]] = {}
    scores_k1: dict[str, dict[str, float]] = {}
    for metric, rmap in tst_matrices.items():
        tprof = r3_profile_and_costs(rmap, n=n)
        scores_k2[metric] = {
            m: float(fmean(tprof["c2"][i] for i in picks))
            for m, picks in nom_k2.items()
        }
        scores_k1[metric] = {
            m: float(fmean(tprof["c1"][i] for i in picks))
            for m, picks in nom_k1.items()
        }

    return dict(
        val_profile=val_prof3,
        scores_k2=scores_k2,
        scores_k1=scores_k1,
    )
