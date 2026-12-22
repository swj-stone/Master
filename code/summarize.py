"""Create tidy tables, first averaging all matched random masks within a task/fold."""

from pathlib import Path
import hashlib
import json
import pandas as pd
from panels import DATASETS

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "analysis"


def extract(folder):
    deletion, witness, search, work = [], [], [], []
    for name in DATASETS:
        for fold in range(5):
            for track in ("exact", "tree", "search"):
                site = folder / name / f"{track}-{fold}"
                raw = (site / "plan.json").read_bytes()
                plan = json.loads(raw)
                outcome = json.loads((site / "outcomes.json").read_bytes())
                times = json.loads((site / "timing.json").read_bytes())
                if outcome["plan_sha256"] != hashlib.sha256(raw).hexdigest():
                    raise ValueError(f"Mismatched records in {site}")
                n = plan["n"]
                key = dict(dataset=name, fold=fold, track=track, n=n)
                work.append(
                    dict(
                        **key,
                        **times,
                        discovery_masks=len(plan["log"]["discovery"]),
                        gate_masks=len(plan["log"]["gate"]),
                        full=outcome["full_test"],
                    )
                )
                for i, (design, result) in enumerate(
                    zip(plan["records"], outcome["records"], strict=True)
                ):
                    game = design["game"]
                    if game["alpha"] != result["alpha"]:
                        raise ValueError("wrong quota")
                    rec = dict(
                        **key,
                        replicate=i if track == "search" else 0,
                        alpha=game["alpha"],
                    )
                    for f in game["features"]:
                        if f["minpi"] != -1:
                            continue
                        row = dict(**rec, label=plan["labels"][f["i"]], **f)
                        if track != "search":
                            for law in ("permutation", "uniform"):
                                for k in (1, 2, 4, 8, 16, 25, 32, 64):
                                    row[f"{law}_{k}"] = 1 - (1 - f[law + "_mass"]) ** k
                        witness.append(row)
                    for d in result["policies"]:
                        deletion.append(
                            dict(
                                **rec,
                                method=d["method"],
                                k=d["proposed"],
                                compression=d["removed"] / n,
                                active=int(d["removed"] > 0),
                                veto=int(d["proposed"] > 0 and not d["removed"]),
                                breach=int(d["breach"]),
                                delta=d["delta"],
                                gate_delta=d["gate_delta"],
                                loss=d.get("loss"),
                                raw_loss=d.get("raw_loss"),
                                lost=int(d["loss"] > 1e-12) if "loss" in d else None,
                            )
                        )
                    runs = {r["method"]: r for r in design.get("searches", [])}
                    values = {r["method"]: r["test_hv"] for r in result["fronts"]}
                    for m, s in runs.items():
                        search.append(
                            dict(
                                **rec,
                                method=m,
                                budget=plan["budget"],
                                initial=s["initial"],
                                queries=s["queries"],
                                points=len(s["front"]),
                                discovery_hv=s["discovery_hv"],
                                test_hv=values[m],
                                vs_paths=values[m] - values["paths"],
                                vs_plain=values[m] - values["plain"],
                                vs_minpi=values[m] - values["minpi"],
                            )
                        )
    return [pd.DataFrame(rows) for rows in (deletion, witness, search, work)]


def main():
    deletion, witness, search, work = extract(BASE / "runs")
    keys = ["dataset", "fold", "track", "n", "replicate", "alpha", "method"]
    units = deletion.groupby(keys, as_index=False).mean(numeric_only=True)
    p = units.loc[units.alpha == 0.95].groupby(
        ["track", "dataset", "method"], as_index=False
    )
    s = search.groupby(["dataset", "fold", "method"], as_index=False).mean(
        numeric_only=True
    )
    hv = s.groupby(["dataset", "method"], as_index=False).agg(
        hv=("test_hv", "mean"),
        sd=("test_hv", "std"),
        diff=("vs_paths", "mean"),
        low=("vs_paths", "min"),
        high=("vs_paths", "max"),
        vs_plain=("vs_plain", "mean"),
        vs_minpi=("vs_minpi", "mean"),
        queries=("queries", "mean"),
    )
    exports = dict(
        deletion=units,
        witnesses=witness,
        searches=search,
        timings=work,
        policies=p[
            ["k", "active", "veto", "compression", "breach", "delta", "loss", "lost"]
        ].mean(),
        hypervolume=hv,
    )
    for name, frame in exports.items():
        frame.to_csv(BASE / f"{name}.csv", index=False)
    print("Generated", {k: len(v) for k, v in exports.items()})


if __name__ == "__main__":
    main()
