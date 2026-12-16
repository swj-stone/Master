"""Check reported empirical counts against exact decimals in the archived measurements."""
import csv
from decimal import Decimal
import hashlib
import io
from pathlib import Path


# Canonical UTF-8 text, with CRLF normalized to LF.
TABLE_SHA256 = "036f20e0ba1808c0499c78700f454977f4652058b6db18af79d5636c5dfe1d8a"
EPS = Decimal("1e-12")
LOSS_LIMIT = Decimal("0.02") + EPS


def parse_table(source):
    """Read the paired measurements and check their configuration IDs and widths."""
    rows = list(csv.DictReader(io.StringIO(source.decode("utf-8"))))
    if len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicated configuration id.")
    if any(not row["k_fast"] == row["k_random_fast"] == row["k_F_fast"] for row in rows):
        raise ValueError("The compared widths differ.")
    return rows


def read_pinned_table(path):
    source = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != TABLE_SHA256:
        raise ValueError("The input table differs from the pinned artifact.")
    return parse_table(source)


def benchmark_counts(claim):
    path = Path(__file__).resolve().parents[2] / "notes/sources/benchmark.csv"
    try:
        rows = read_pinned_table(path)
    except ValueError as error:
        return False, str(error)
    counts = {key: 0 for key in (
        "cases", "reduced", "reduced_faster", "joint_sampled", "joint_exhaustive",
        "joint_F", "joint_random", "joint_sampled_and_random", "score_wins_over_random",
        "strict_score_time_wins_over_random")}
    for row in rows:
        def faster(method, comparison):
            return all(Decimal(row[f"total_ms{i}_{method}"]) < Decimal(row[f"total_ms{i}_{comparison}"])
                       for i in (1, 2))

        counts["cases"] += 1
        success = {}
        for arm, tag in (("fast", "sampled"), ("single", "exhaustive"),
                         ("F_fast", "F"), ("random_fast", "random")):
            reduced = int(row[f"k_{arm}"]) < int(row["p"])
            reduced_faster = reduced and faster(arm, "full")
            loss = Decimal(row["score_full"]) - Decimal(row[f"score_{arm}"])
            success[arm] = reduced_faster and loss <= LOSS_LIMIT
            counts[f"joint_{tag}"] += success[arm]
            if arm == "fast":
                counts["reduced"] += reduced
                counts["reduced_faster"] += reduced_faster
        counts["joint_sampled_and_random"] += success["fast"] and success["random_fast"]
        win = Decimal(row["score_fast"]) - Decimal(row["score_random_fast"]) > EPS
        counts["score_wins_over_random"] += win
        counts["strict_score_time_wins_over_random"] += win and faster("fast", "random_fast")
    if set(claim) != counts.keys():
        return False, "Expected exactly the specified statistic names."
    if any(type(v) is not int for v in claim.values()):
        return False, "Expected integer counts for all statistics."
    wrong = {key: counts[key] for key in counts if counts[key] != claim[key]}
    return (False, f"Recomputed counts differ: {wrong}") if wrong else (True, f"All counts agree: {counts}")


CHECKERS = {"benchmark_counts": benchmark_counts}

