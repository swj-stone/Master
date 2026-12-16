"""Summarize the recorded-clock replay and the independent deterministic refits.

From history/, pick a new scratch directory and run
  .\\thesis-python.ps1 -m research.single_reproduction.replay archived --out tmp/check/timing
  .\\thesis-python.ps1 -m research.single_reproduction.inputs_trace --out tmp/check/refits
  .\\thesis-python.ps1 -m research.loopgt.evidence.report tmp/check
The last command writes the JSON report to stdout. No new timing sample is used.
"""

import argparse
import hashlib
import json
from pathlib import Path

from research.single_reproduction import paper_evidence as paper


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def count(mask):
    return int(mask.sum())


def contrast(cases, control):
    delta = cases.score_fast - cases["score_" + control]
    return {
        "configurations": len(cases),
        "gained_at_least_0.02": count(delta >= 0.02),
        "absolute_change_below_0.02": count(delta.abs() < 0.02),
        "lost_at_least_0.02": count(delta <= -0.02),
    }


def report(replay):
    main_path = replay / "timing/merged/all-405.csv"
    transfer_path = replay / "timing/transfer.csv"
    reference = paper.ROOT / "research/single_reproduction"
    inputs = {}
    for observed, recorded in (
        (main_path, paper.EVIDENCE / "evidence-extension/all-405.csv"),
        (transfer_path, paper.EVIDENCE / "evidence/transfer.csv"),
    ):
        expected = digest(recorded)
        if digest(observed) != expected:
            raise ValueError(f"Replayed CSV differs from {recorded}")
        inputs[recorded.relative_to(paper.ROOT).as_posix()] = expected

    observed = json.loads((replay / "refits/inputs-verified.json").read_text(encoding="utf8"))
    expected = json.loads((reference / "inputs-verified.json").read_text(encoding="utf8"))
    if observed != expected:
        raise ValueError("Refit coverage differs from archived coverage.")

    main = paper.read(main_path)
    ablation_path = paper.EVIDENCE / "evidence/ablation-cases.csv"
    ablation = paper.read(ablation_path)
    inputs[ablation_path.relative_to(paper.ROOT).as_posix()] = digest(ablation_path)
    sampled = paper.joint(main, "fast")
    random = paper.joint(main, "random_fast")
    direct = (main.score_fast > main.score_random_fast + paper.EPS) & (
        paper.ratio(main, "fast", "random_fast") < 1
    )
    if not main.k_fast.equals(main.k_random_fast):
        raise ValueError("Random comparator differs in width.")

    wide = main.loc[main.p > 32, ["case_id", "k_fast", "score_fast", "cols_sha_fast"]]
    ids = list(wide.columns)
    if not ablation[ids].reset_index(drop=True).equals(wide.reset_index(drop=True)):
        raise ValueError("Ablation rows do not match the wider configurations.")
    if not ablation.k_marginal.equals(ablation.k_fast):
        raise ValueError("Marginal-ranking control differs in width.")
    k_change = ablation.k_fast - ablation.k_unadjusted
    return {
        "input_sha256": inputs,
        "replayed_score_and_support_coverage": observed,
        "paired_clock_source": "Archived per-process medians, selection through prediction.",
        "joint_criterion": "Retains fewer columns, faster than Full in both processes, and score at least Full minus 0.02, with the paper's score tolerance.",
        "passes_by_method": {
            arm: count(paper.joint(main, arm))
            for arm in ("fast", "single", "F_fast", "random_fast")
        },
        "paired_joint_criterion_against_full_at_sampled_width": {
            "both_pass": count(sampled & random),
            "sampled_only": count(sampled & ~random),
            "random_only": count(~sampled & random),
            "neither_passes": count(~sampled & ~random),
        },
        "sampled_beats_random_in_score_and_both_clocks": count(direct),
        "at_fixed_ranking_adjusted_k_vs_unadjusted_k": {
            "smaller": count(k_change < 0),
            "same": count(k_change == 0),
            "larger": count(k_change > 0),
        },
        "score_change_units": "Sampled score minus control score, on the original task metric. The two 0.02 cutoffs are inclusive.",
        "score_changes": {
            name: {
                "fixed_width_vs_marginal_ranking": contrast(cases, "marginal"),
                "fixed_ranking_vs_unadjusted_width": contrast(cases, "unadjusted"),
            }
            for name, cases in [("all_wide", ablation), *ablation.groupby("task")]
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_dir", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(report(arguments.replay_dir), indent=2))

