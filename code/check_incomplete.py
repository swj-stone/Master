"""Post-hoc masking study, based only on discovery records with known truth."""

import csv
import json
from statistics import fmean, median

from availability import profile
from completion_bounds import score_bounds
from fronts import completion
from run_index import OUT, DATASETS, N, EPS


def main():
    records = []
    full = (1 << N) - 1
    for t, task in enumerate(DATASETS):
        for f in range(5):
            p = json.loads((OUT / task / str(f) / "plan.json").read_bytes())
            scores = {int(m): x for m, x in p["scores"].items()}
            seed = 731000 + 1000 * t + 100 * f + 2
            observed = completion(
                {m: scores[m] for m in (0, full)},
                full,
                N,
                8 * N + 2,
                scores.__getitem__,
                seed,
            )
            assert len(observed) == 66
            estimates = profile(observed, N, 1)
            for i, feat in enumerate(p["features"]):
                for k in range(2):
                    known = feat[f"order{k}"]
                    est = estimates[k][i]
                    lower, upper = score_bounds(observed, N, i, k)
                    if not lower - EPS <= known <= upper + EPS:
                        raise ArithmeticError("known full score outside sharp bounds")
                    records.append(
                        dict(
                            dataset=task,
                            fold=f,
                            seed=seed,
                            group=i,
                            label=p["labels"][i],
                            order=k,
                            full=known,
                            archive=est,
                            lower=lower,
                            upper=upper,
                            width=upper - lower,
                            error=est - known,
                        )
                    )
    with (OUT / "incomplete.csv").open("w", encoding="utf-8", newline="") as file:
        w = csv.DictWriter(file, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    report = {}
    for k in range(2):
        block = [r for r in records if r["order"] == k]
        report[k] = dict(
            groups=len(block),
            above=sum(r["error"] > EPS for r in block),
            below=sum(r["error"] < -EPS for r in block),
            equal=sum(abs(r["error"]) <= EPS for r in block),
            false_zero=sum(r["archive"] <= EPS < r["full"] for r in block),
            true_zero=sum(r["full"] <= EPS for r in block),
            average_absolute_error=fmean(abs(r["error"]) for r in block),
            median_width=median(r["width"] for r in block),
            lower_zero=sum(r["lower"] <= EPS for r in block),
            upper_zero=sum(r["upper"] <= EPS for r in block),
        )
    summary = json.dumps(report, indent=2)
    (OUT / "incomplete.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
