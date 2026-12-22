"""Compute the feature commitment profile of locked two-deletion Segment plans.

Group indices are zero-based, with group 0 in the least significant bit.
The profile uses only frozen Segment risks. The external check compares the
two row means over tied selections, once per panel, after computing the profile.
"""

import csv
import json
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from math import isfinite
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1] / "analysis" / "regret"
EPS = 1e-12
GROUPS = range(8)
PAIRS = {(1 << i) | (1 << j): (i, j) for i, j in combinations(GROUPS, 2)}


def require(ok, context):
    if not ok:
        raise ValueError(context)


def read_locked(path, digest):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, path)
    return json.loads(data)


def profile(segment, labels):
    """Return signed powers and a summary of both orders for every pair."""
    risks = {int(d): v for d, v in segment["risks"].items()}
    require(risks.keys() == PAIRS.keys(), "incomplete Segment pair risks")
    require(all(isfinite(v) and v >= 0 for v in risks.values()), "invalid risk")
    value = {d: -v for d, v in risks.items()}
    value[0] = max(value.values())
    require(-value[0] == segment["value"], "invalid optimum")
    optimum = sorted(d for d in PAIRS if value[d] == value[0])
    # For these locked panels the numerical tolerance adds no extra ties.
    require(optimum == segment["selected"], "near tie differs from exact optimum")
    for i in GROUPS:
        value[1 << i] = max(value[d] for d in PAIRS if d & (1 << i))

    p0, p1, records = {}, {}, []
    for i in GROUPS:
        bit = 1 << i
        p0[i] = value[bit] - value[0]
        second = {j: value[bit | (1 << j)] - value[1 << j] for j in GROUPS if j != i}
        p1[i] = min(second.values())
        require(p0[i] <= 0 and max(second.values()) <= 0, ("positive marginal", i))
        require(p1[i] <= p0[i], ("power increased with order", i))
        records.append(
            dict(
                group=i,
                label=labels[i],
                V_empty=value[0],
                V_i=value[bit],
                P0=p0[i],
                P1=p1[i],
                best_partners=[
                    j for j in second if value[bit | (1 << j)] == value[bit]
                ],
                worst_predecessors=[j for j in second if second[j] == p1[i]],
            )
        )

    zeros = [i for i in GROUPS if p0[i] == 0]
    lower_slack, upper_slack, errors, failures = [], [], [], []
    for d, (i, j) in PAIRS.items():
        excess = risks[d] + value[0]
        lower_slack.append(excess - max(-p0[i], -p0[j]))
        for a, b in ((i, j), (j, i)):
            step = value[d] - value[1 << a]
            errors.append(abs(excess + p0[a] + step))
            upper_slack.append(-p0[a] - p1[b] - excess)
            require(
                (p0[a] == 0 and step == 0) == (d in optimum),
                ("zero-path equivalence", a, b),
            )
        if i in zeros and j in zeros and d not in optimum:
            failures.append([i, j, risks[d]])
    require(max(errors) <= EPS, "telescoping discrepancy")
    require(min(lower_slack + upper_slack) >= -EPS, "commitment bound violated")
    return records, dict(
        pairs_checked=len(lower_slack),
        orders_checked=len(upper_slack),
        max_telescope_error=max(errors),
        min_lower_slack=min(lower_slack),
        min_upper_slack=min(upper_slack),
        optimum=-value[0],
        optimal_pairs=[list(PAIRS[d]) for d in optimum],
        zero_groups=zeros,
        zero_pair_failure=int(bool(failures)),
        failed_pairs_with_risks=failures,
        worst_zero_pair_excess=max((v + value[0] for _, _, v in failures), default=0.0),
    )


def write_csv(filename, rows):
    with (ROOT / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    lock = json.loads((ROOT / "segment_lock.json").read_bytes())
    with (ROOT / "segment_folds.csv").open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["method"] == "segment"]
    outcomes = {f"{row['dataset']}-{row['fold']}.json": row for row in rows}
    require(len(rows) == len(lock) == 650 and lock.keys() == outcomes.keys(), "panels")
    features, checks = [], []
    batches = defaultdict(list)
    for filename, digest in sorted(lock.items()):
        plan = read_locked(ROOT / "segment_plans" / filename, digest)
        require(filename == f"{plan['dataset']}-{plan['fold']}.json", filename)
        labels = [""] * len(GROUPS)
        if plan["source"] == "real":
            labels = read_locked(ROOT / "real" / filename, plan["validation_sha256"])[
                "labels"
            ]
        records, summary = profile(plan["segment"], labels)

        row = outcomes[filename]
        batch = "fresh" if plan["source"] == "fresh" else "initial"
        study = "real" if plan["source"] == "real" else plan["dataset"]
        require((batch, study) == (row["batch"], row["study"]), filename)
        metadata = dict(
            batch=batch, study=study, dataset=plan["dataset"], fold=plan["fold"]
        )
        features.extend({**metadata, **record} for record in records)
        external, stress = float(row["regret"]), float(row["segment_risk"])
        require(int(row["ties"]) == len(summary["optimal_pairs"]), filename)
        require(
            abs(stress - summary["optimum"]) <= EPS and isfinite(external), filename
        )
        check = dict(
            **metadata,
            **summary,
            segment_risk=stress,
            external_regret=external,
            exceeds_segment=int(external > stress + EPS),
        )
        checks.append(check)
        batches[batch, study].append(check)
        if summary["zero_pair_failure"]:
            print(filename, summary)
    write_csv("profile.csv", features)
    write_csv("profile_checks.csv", checks)
    print("batch study panels with_ties zero_pair_failure exceeds_segment frequency")
    for key, group in sorted(batches.items()):
        print(
            *key,
            len(group),
            sum(len(x["optimal_pairs"]) > 1 for x in group),
            sum(x["zero_pair_failure"] for x in group),
            sum(x["exceeds_segment"] for x in group),
            fmean(x["exceeds_segment"] for x in group),
        )


if __name__ == "__main__":
    main()
