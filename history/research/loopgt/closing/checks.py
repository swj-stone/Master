"""Check the archived V16 inputs, reproduce method summaries and stress-test the price window."""

import argparse
from collections import defaultdict
import csv
from decimal import Decimal as D
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from research.group_peer.selector import _choose
from research.loopgt.closing.panel import PINS, load, recompute, require

BASE = Path(__file__).resolve().parent
HISTORY = BASE.parents[2]
EVIDENCE = HISTORY / "research/group_peer/evidence"


def window_check(rows):
    diagnostics = []
    for row in rows:
        if not int(row["checked"]):
            continue
        d = int(row["offered"])
        w = d // 2
        a, b = Q(row["reward_half"]), Q(row["reward_all"])
        weak, both = Q(row["gain_half"]), Q(row["gain_all"])
        strong = both - weak
        lo, hi = weak / a, strong / (b - a)
        cross = both / b
        scales = {Q(0), Q(1, 2), Q(1), Q(2), lo, hi, cross, (lo + hi) / 2}
        for t in scales:
            drop = _choose(d, w, (0, strong, weak), (t * a, t * b))
            utility = {0: Q(0), w: t * a - weak, d: t * b - both}
            require(drop == max(utility, key=utility.get), "Incorrect maximizer")
            require((drop == w) == (lo < t <= hi), "Tie or feasibility error")
        diagnostics.append(
            dict(
                case_id=row["case_id"],
                dataset=row["dataset"],
                lower_open=str(lo),
                upper_closed=str(hi),
                feasible=int(lo < hi),
                half=int(lo < Q(1, 2) <= hi),
                default=int(lo < 1 <= hi),
                double=int(lo < 2 <= hi),
                scale_tests=len(scales),
            )
        )
    return diagnostics


def summary(rows, counts):
    groups = defaultdict(list)
    for row in rows:
        groups[row["arm"]].append(row)
    for arm, group in groups.items():
        scores = defaultdict(list)
        for r in group:
            metric = {"r2": "R2", "balanced_accuracy": "BA"}.get(
                r["metric"], r["metric"]
            )
            scores[metric].append(D(r["score"]))
        for metric, n in (("AUC", 55), ("BA", 182), ("R2", 168)):
            require(len(scores[metric]) == n, "Metric labels changed")
        yield dict(
            arm=arm,
            median_k_over_p=round(median(D(r["k"]) / D(r["p"]) for r in group), 6),
            **{key: round(mean(scores[key]), 7) for key in sorted(scores)},
            select_s=sum(D(r["select_ms1"]) + D(r["select_ms2"]) for r in group) / 2000,
            total_s=sum(D(r["total_ms1"]) + D(r["total_ms2"]) for r in group) / 2000,
            joint=counts["joint_" + arm] if arm != "full" else "",
            strict=counts["strict_" + arm] if arm != "full" else "",
        )


def write_table(path, data):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staged_sources", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    folder = args.staged_sources
    protocol = load(folder, "protocol.json")
    for name, digest in protocol["hashes"].items():
        path = HISTORY / name
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == digest,
            f"Changed file {name}",
        )
    for name in ("audit.csv", "stability.csv", "paired.csv"):
        require(
            hashlib.sha256((args.evaluation / name).read_bytes()).hexdigest()
            == PINS[name],
            f"Replay differs for {name}",
        )
    panel = recompute(folder)
    target = json.loads((BASE / "evidence/panel.json").read_text())["data"]
    require(dict(panel["counts"]) == target, "Certificate mismatch")
    windows = window_check(load(folder, "audit.csv"))
    methods = list(summary(load(folder, "paired.csv"), panel["counts"]))
    args.out.mkdir(parents=True, exist_ok=True)
    write_table(args.out / "price-windows.csv", windows)
    write_table(args.out / "methods.csv", methods)
    write_table(args.out / "source-cases.csv", panel.pop("details"))
    (args.out / "panel-summary.json").write_text(
        json.dumps(panel, indent=2, default=str) + "\n", encoding="utf8"
    )
    print(
        f"{len(protocol['hashes'])} protocol files, 426 decisions and 2656 seed rows checked."
    )
    print(
        {
            key: sum(w[key] for w in windows)
            for key in ("scale_tests", "feasible", "half", "default", "double")
        }
    )


if __name__ == "__main__":
    main()
