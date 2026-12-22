"""Threshold MinPI sensitivity on the locked benchmark panels (Table A5)."""

from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean

import pandas as pd

from experiment.algorithms.decision_rules import evaluate_menus_fast
from experiment.algorithms.threshold_game import evaluate_game, exact_edges
from experiment.benchmarks.protocol import FAMILIES, N_GROUPS

QUOTAS = (0.8, 0.85, 0.9, 0.95, 0.975, 1.0)
_EDGES = exact_edges(N_GROUPS)
_PAIRS = tuple(combinations(range(N_GROUPS), 2))


def iter_locked_panels(scores_dir: Path, evaluation_dir: Path):
    """Yield validation and test tables paired with their verified decision plans."""
    lock_bytes = (evaluation_dir / "lock.json").read_bytes()
    expected = (evaluation_dir / "lock.sha256").read_text(encoding="ascii").strip()
    if sha256(lock_bytes).hexdigest() != expected:
        raise ValueError("Validation lock checksum mismatch")

    for stem, panel in sorted(json.loads(lock_bytes).items()):
        val_bytes = (scores_dir / "validation" / stem).read_bytes()
        digest = sha256(val_bytes).hexdigest()
        if digest != panel["validation_sha256"]:
            raise ValueError(f"Validation scores differ from lock for {stem}")
        val = json.loads(val_bytes)
        test = json.loads((scores_dir / "external" / stem).read_bytes())
        if test["validation_sha256"] != digest:
            raise ValueError(f"Test scores refer to different validation scores for {stem}")
        task, fold = panel["task_id"], panel["fold_id"]
        if any((p["task_id"], p["fold_id"]) != (task, fold) for p in (val, test)):
            raise ValueError(f"Mismatched task or fold for {stem}")
        for family in FAMILIES:
            for regime in ("pc", "random"):
                v = val["families"][family][regime]
                t = test["families"][family][regime]
                plan = panel["families"][family][regime]
                yield (
                    task, fold, family, regime, v["first"], v["second"],
                    t["first"], t["second"], plan,
                )


def _quota_choices(va, vb):
    """Rank pairs on the validation midpoint, keeping every exact tie."""
    mid = {j: (x + y) / 2 for j, (x, y) in enumerate(zip(va, vb, strict=True))}
    picks = {}
    for quota in QUOTAS:
        if mid[(1 << N_GROUPS) - 1] > 0:
            game = evaluate_game(mid, _EDGES, quota, exact=True)
            costs = [row["minpi"] for row in game["features"]]
        else:
            costs = [0] * N_GROUPS
        scores = {(1 << i) | (1 << j): costs[i] + costs[j] for i, j in _PAIRS}
        best = min(scores.values())
        picks[quota] = sorted(mask for mask, score in scores.items() if score == best)
    return picks


def quota_panels(scores_dir: Path, evaluation_dir: Path) -> pd.DataFrame:
    """Score the six validation quotas using the original locked deployment menus."""
    rows = []
    for task, fold, family, regime, va, vb, ta, tb, plan in iter_locked_panels(
        scores_dir, evaluation_dir
    ):
        up = plan["upstream"]
        choices = _quota_choices(va, vb)
        if choices[0.95] != up["chosen"]["minpi"]:
            raise ValueError(f"MinPI lock mismatch for {task}/{fold}/{family}/{regime}")
        losses = evaluate_menus_fast(up["menus"], ta, tb, n=N_GROUPS, r=2)
        for quota, masks in choices.items():
            rows.append(
                dict(
                    task_id=task, fold_id=fold, family=family, regime=regime,
                    quota=quota, ties=len(masks), all28=int(len(masks) == len(_PAIRS)),
                    L=fmean(losses[m]["policy"] for m in masks),
                    Fixed=fmean(losses[m]["fixed"] for m in masks),
                    Rv=fmean(losses[m]["oracle"] for m in masks),
                )
            )
    return pd.DataFrame(rows)
