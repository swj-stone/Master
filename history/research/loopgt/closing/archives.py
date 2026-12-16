"""Replay the ten common arms in V8 through V16 from paired timing archives.

Run from history with .\\thesis-python.ps1 -m research.loopgt.closing.archives
No imports from the selectors or their reporting modules are required.
"""
import csv
import hashlib
import io
import json
import re
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
OUTPUT = HERE / "evidence"
ROUNDS = "crossfit consensus guarded substitute vote press joint triage group".split()
MATCHED = "v1 v4 unadjusted v7 v8 marginal_fixed F_v3 random_v3".split()
ARMS = [*MATCHED, "marginal_own", "full"]
CASES = range(426)
META = "panel case_id cohort dataset fold seed p task metric n_train n_test".split()
INPUT = "train_sha target_sha test_sha truth_sha".split()
OUTPUT_HASH = "cols_sha pred_sha decision_sha".split()
STABLE = [*META, *INPUT, "arm", "k", "score", *OUTPUT_HASH]
LIMIT = Decimal("0.02") + Decimal("1e-12")


def read_round(name):
    path = RESEARCH / f"{name}_peer/evidence/paired.csv"
    raw = path.read_bytes()
    rows = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        arm = row["arm"]
        if arm not in ARMS:
            continue
        key = (int(row["case_id"]), arm)
        if key in rows:
            raise ValueError((name, key, "duplicate"))
        for field in INPUT + OUTPUT_HASH:
            if field == "decision_sha" and row[field] == "":
                continue
            if not re.fullmatch("[0-9a-f]{64}", row[field]):
                raise ValueError((name, key, field))
        if not (1 <= int(row["k"]) <= int(row["p"]) and Decimal(row["score"]).is_finite()):
            raise ValueError((name, key, "width or score"))
        for j in (1, 2):
            s, t = (Decimal(row[f"{part}_ms{j}"]) for part in ("select", "total"))
            if not (t.is_finite() and 0 < t and 0 <= s <= t):
                raise ValueError((name, key, "time"))
        rows[key] = row
    if rows.keys() != {(i, a) for i in CASES for a in ARMS}:
        raise ValueError((name, "incomplete case/arm coverage"))
    for (i, a), row in rows.items():
        full = rows[i, "full"]
        if full["p"] != full["k"] or any(row[k] != full[k] for k in META + INPUT):
            raise ValueError((name, i, a, "invalid full comparator or unpaired input"))
        if a in MATCHED and row["k"] != rows[i, "v4"]["k"]:
            raise ValueError((name, i, a, "width differs from V4"))
    return rows, {"archive": path.relative_to(RESEARCH.parent).as_posix(),
                  "sha256": hashlib.sha256(raw).hexdigest()}


def hits(rows, arm, saving):
    result = set()
    for i in CASES:
        r, f = rows[i, arm], rows[i, "full"]
        if int(r["k"]) == int(r["p"]) or Decimal(f["score"]) - Decimal(r["score"]) > LIMIT:
            continue
        if all(100 * Decimal(r[c]) < (100 - saving) * Decimal(f[c])
               for c in ("total_ms1", "total_ms2")):
            result.add(i)
    return result


def compare(series, ref):
    a, b = series["unadjusted"], series[ref]
    diff = [len(x) - len(y) for x, y in zip(a, b, strict=True)]
    return {"wins": sum(d > 0 for d in diff), "ties": diff.count(0),
            "losses": sum(d < 0 for d in diff), "count_differences": diff}


def main():
    OUTPUT.mkdir(exist_ok=True)
    summary, sources = [], []
    flags = {s: {a: [] for a in ARMS if a != "full"} for s in (0, 10)}
    reference = None
    for number, name in enumerate(ROUNDS, start=8):
        rows, source = read_round(name)
        sources.append(dict(version=number, **source))
        if reference is None:
            reference = rows
        for key, row in rows.items():
            for field in STABLE:
                if row[field] != reference[key][field]:
                    raise ValueError((name, key, field, "differs from V8 archive"))
        for arm in ARMS:
            record = dict(version=number, arm=arm, cases=len(CASES))
            for part in ("select", "total"):
                record[f"sum_{part}_ms"] = sum(
                    Decimal(rows[i, arm][f"{part}_ms{j}"]) for i in CASES for j in (1, 2)
                ) / 2
            for saving, series in flags.items():
                if arm != "full":
                    series[arm].append(hits(rows, arm, saving))
                    record[f"joint_gt_{saving}pct"] = len(series[arm][-1])
            summary.append(record)

    report = {
        "scope": "Historical timing contexts with different arm schedules on the same cases. "
                 "The nine archives reuse test sets and measurements may be dependent.",
        "verification": "Exact CSV string equality across archives, including scores. "
                        "No tolerance. Empty decision hashes are allowed. Checks compare archived "
                        "hashes and do not regenerate predictions.",
        "fields_checked": STABLE, "common_arms": ARMS, "cases_per_arm": len(CASES),
        "comparisons_to_first_archive": (len(ROUNDS) - 1) * len(ARMS) * len(CASES),
        "same_width_checked": MATCHED,
        "width": "marginal_fixed, F_v3 and random_v3 receive V4's K before timing. V6 "
                 "(unadjusted) and V8 have the same K. marginal_own chooses its own K.",
        "timing": "Sum of two-pass means of reported per-pass medians in milliseconds. "
                  "Total includes selection, preprocessing, fitting and prediction.",
        "joint": "k < p, full score minus arm score <= 0.02 + 1e-12 on the raw scale "
                 "and strictly more than the specified saving vs full in both passes. "
                 "Blank for full. Wins compare joint counts per archive.",
        "archives": sources,
    }
    for saving, series in flags.items():
        switches = set.union(*series["v8"]) - set.intersection(*series["v8"])
        report[f"joint_gt_{saving}pct"] = {
            "v6_vs": {a: compare(series, a) for a in ("v1", "v8", "marginal_fixed", "marginal_own")},
            "v8_counts": list(map(len, series["v8"])),
            "v8_cases_with_both_outcomes": len(switches),
            "v8_switch_case_ids": sorted(switches),
        }
    with (OUTPUT / "archive-summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    text = json.dumps(report, indent=2) + "\n"
    (OUTPUT / "archive-check.json").write_text(text, encoding="utf-8", newline="\n")
    for saving in flags:
        result = report[f"joint_gt_{saving}pct"]
        print(f">{saving}%: V8 {result['v8_counts']}, switched {result['v8_cases_with_both_outcomes']}")
        print("V6 vs", result["v6_vs"])


if __name__ == "__main__":
    main()
