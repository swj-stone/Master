"""Cost of extracting availability profiles from existing discovery archives.

Run ../venv/Scripts/python.exe -B code/index_cost.py from Icomp. Each timing
starts with a fresh Archive. No learner, search or test score is involved.
"""

import csv
import hashlib
import json
import platform
from math import comb
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

from availability import Archive


BASE = Path(__file__).resolve().parents[1] / "analysis"


def measure(path):
    plan = json.loads(path.read_text(encoding="utf-8"))
    n = plan["n"]
    record = plan["records"][0]
    (plain,) = [s for s in record["searches"] if s["method"] == "plain"]
    masks = plain["masks"]
    scores = {s: plan["discovery"][str(s)] for s in masks}
    if not (2 <= n <= 100 and len(scores) == len(masks) == plan["budget"] == 8 * n + 2):
        raise ValueError(f"Unexpected panel or archive size in {path}")
    if (
        path.parent.name != str(plan["fold"])
        or path.parent.parent.name != plan["dataset"]
    ):
        raise ValueError(f"Incorrect archive identity in {path}")
    digest = hashlib.sha256(json.dumps(sorted(scores.items())).encode()).hexdigest()

    start = perf_counter_ns()
    archive = Archive(scores, n)
    p, q = archive.profile(1)
    elapsed_ms = (perf_counter_ns() - start) / 1e6
    info = archive.envelope.cache_info()

    # Every interval visits two envelopes. At order 1 each root has exactly
    # as many children as its selected fallback has distinct groups. Check
    # these two counts independently, outside the timed region.
    contexts = n**2 + sum(
        fallback.bit_count()
        for i in range(n)
        for _, fallback in archive.envelope(1 << i)[1:]
    )
    max_envelopes = 1 + n + comb(n, 2)
    if (
        info.hits + info.misses != 2 * contexts
        or not n**2 <= contexts <= n**3
        or info.misses != info.currsize
        or not n + 1 <= info.currsize <= max_envelopes
        or len(p) != n
        or len(q) != n
        or any(not 0 <= x <= y + 1e-12 for x, y in zip(p, q))
    ):
        raise ArithmeticError(f"Profile or traversal count failed in {path}")
    return dict(
        dataset=plan["dataset"],
        fold=plan["fold"],
        seed=record["seed"],
        n=n,
        scored_masks=len(scores),
        ms=elapsed_ms,
        envelopes=info.currsize,
        all_envelopes=max_envelopes,
        envelope_fraction=info.currsize / max_envelopes,
        contexts=contexts,
        all_contexts=n**3,
        context_fraction=contexts / n**3,
        scores_sha256=digest,
    )


def summary(rows):
    result = {"archives": len(rows)}
    for key in (
        "ms",
        "envelopes",
        "all_envelopes",
        "envelope_fraction",
        "contexts",
        "all_contexts",
        "context_fraction",
    ):
        xs = [r[key] for r in rows]
        qs = quantiles(xs, n=100, method="inclusive")
        result[key] = dict(
            min=min(xs),
            q25=qs[24],
            median=median(xs),
            q75=qs[74],
            p95=qs[94],
            max=max(xs),
        )
    return result


def main():
    paths = sorted((BASE / "comparison").glob("*/*/plan.json"))
    names = sorted({p.parent.parent.name for p in paths})
    expected = {(name, str(f)) for name in names for f in range(5)}
    if (
        len(names) != 10
        or {(p.parent.parent.name, p.parent.name) for p in paths} != expected
    ):
        raise ValueError("Expected ten datasets with five folds each")
    rows = [measure(p) for p in paths]
    report = dict(
        protocol="First seed per comparison plan, plain masks only, discovery values. One sequential timing per archive, fresh cache. Includes Archive construction and profile(1). Excludes file parsing, score lookup, diagnostic checks, learner fitting and search.",
        interpretation="Postprocessing cost only. Fractions describe work counts against enumeration, not speedups.",
        contexts="Each yielded (group, positive budget, withdrawal) uses two envelope lookups. Count verified by root fallback sizes. Full scan uses n^3 contexts.",
        envelopes="Fresh cache entries after profile(1), compared with 1+n+choose(n,2) distinct removal masks.",
        quantiles="Linear interpolation at (sample size - 1) times probability.",
        python=platform.python_version(),
        platform=platform.system(),
        processor=platform.processor(),
        module_sha256=hashlib.sha256(
            Path(__file__).with_name("availability.py").read_bytes()
        ).hexdigest(),
        overall=summary(rows),
        by_n={
            n: summary([r for r in rows if r["n"] == n])
            for n in sorted({r["n"] for r in rows})
        },
        by_dataset={
            name: summary([r for r in rows if r["dataset"] == name]) for name in names
        },
    )
    dest = BASE / "index"
    with (dest / "cost.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (dest / "cost.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for n, group in report["by_n"].items():
        print(n, group["archives"], group["ms"])
    print("n=100", report["by_n"][100])
    print("overall", report["overall"])


if __name__ == "__main__":
    main()
