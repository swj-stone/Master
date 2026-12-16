"""Regenerate the manuscript tables and supporting records from both panels."""

from pathlib import Path

import pandas as pd
from research.final_check.summarize import frames, HASHES

BASE = Path(__file__).resolve().parent
EVIDENCE = BASE.parents[2] / "research/final_check"
LABELS = {
    "peer": "Single-peer",
    "automatic": "Marginal, own $K$",
    "matched": "Marginal, given $K$",
    "F_fixed": "$F$, given $K$",
    "random_fixed": "Random, given $K$",
    "full": "Full",
}
GROUPS = {
    "small": r"$p\le32$",
    "large": r"$p>32$",
    "tall": r"$n\ge5{,}000$",
    "wide": r"$p>2{,}048$",
    "classification": "Classification",
    "regression": "Regression",
    "first_input": "First of each input",
    "omit_isolet": "Excluding ISOLET",
    "omit_top_two": "Excluding ISOLET and Gisette",
}
MEASURES = {
    "BA": "Balanced accuracy",
    "AUC": "ROC AUC",
    "R2": "$R^2$",
    "mean_batch_BA": "BA by batch",
    "mean_person_BA": "BA by person",
    "mean_person_worst_device_BA": "Worst device by person",
    "mean_speaker_BA": "BA by speaker",
    "molecule_balanced_accuracy": "BA by molecule",
}
SOURCES = {
    "iris": "Iris",
    "california_housing": "California housing",
    "ionosphere": "Ionosphere",
    "sonar": "Sonar",
    "landsat": "Landsat",
    "spectf": "SPECTF",
    "music_latitude": "Music, latitude",
    "music_longitude": "Music, longitude",
}


def save(name, rows):
    text = "".join(" & ".join(map(str, r)) + r" \\" + "\n" for r in rows)
    (BASE / "tables").mkdir(exist_ok=True)
    (BASE / "tables" / (name + ".tex")).write_text(text, encoding="utf8")


def number(v):
    return f"{v:.3f}".replace("-", "$-$")


def build(folder, study):
    data = frames(folder)
    out = pd.concat([data[key].reset_index() for key in LABELS], ignore_index=True)
    out.insert(0, "study", study)
    raw = pd.read_csv(folder / "clocks.csv.gz", float_precision="round_trip")
    raw = raw.loc[raw.arm.isin(LABELS)].copy()
    raw.insert(0, "study", study)
    comparison = pd.read_csv(folder / "comparisons.csv", keep_default_na=False)
    comp = comparison[comparison.arm.isin(LABELS)].copy()
    comp.insert(0, "study", study)
    rows = []
    for key, label in LABELS.items():
        d = data[key]
        rows.append(
            [
                label,
                f"{100 * d.retained.median():.1f}",
                f"{d.select_ms.sum():.2f}",
                f"{d.total_ms.sum():.1f}",
                f"{(d.total_ms / data['full'].total_ms).median():.3f}",
                *(
                    [d.safe.sum(), d.fast.sum(), d.joint.sum(), d.strict.sum()]
                    if key != "full"
                    else ["--"] * 4
                ),
            ]
        )
    save(study, rows)
    a = data["peer"]
    if study == "development":
        assert a.index.tolist() == list(range(426))
        strata = []
        for group, label in GROUPS.items():
            rec = comp[comp.group == group].set_index("arm")
            strata.append(
                [label, rec.loc["peer", "n"]]
                + [rec.loc[arm, "joint"] for arm in list(LABELS)[:-1]]
            )
        save("groups", strata)
        scores = []
        for metric, label in MEASURES.items():
            mask = a.metric == metric
            scores.append(
                [label, mask.sum()]
                + [number(data[key].score[mask].mean()) for key in LABELS]
            )
        save("scores", scores)
        pairs = []
        for arm, label in list(LABELS.items())[1:]:
            record = comp[(comp.group == "all") & (comp.arm == arm)].iloc[0]
            pairs.append(
                [
                    label,
                    record.same_set,
                    record.wins,
                    record.ties,
                    record.losses,
                    record.faster,
                    record.slower,
                    record.higher_faster,
                ]
            )
        save("pairs", pairs)
    else:
        assert a.index.tolist() == list(range(24)) and set(a.dataset) == set(SOURCES)
        scores = []
        for name, label in SOURCES.items():
            mask = a.dataset == name
            d = a[mask]
            scores.append(
                [
                    label,
                    int(d.p.iloc[0]),
                    int(d.k.median()),
                    number(d.score.mean()),
                    number(data["full"].score[mask].mean()),
                    number(d.loss.mean()),
                    f"{(d.total_ms / data['full'].total_ms[mask]).median():.3f}",
                    d.joint.sum(),
                    data["matched"].joint[mask].sum(),
                ]
            )
        save("extra", scores)
    return out, raw, comp


if __name__ == "__main__":
    source = EVIDENCE / "validated"
    panels = [build(source, "development")]
    extra = build(EVIDENCE / "confirmation", "additional")
    assert panels[0][0][HASHES].merge(extra[0][HASHES], on=HASHES).empty
    panels.append(extra)
    results, clocks, comparisons = [
        pd.concat(tables, ignore_index=True) for tables in zip(*panels)
    ]
    audits = []
    for dataset, folder in [
        ("development", source),
        ("additional", EVIDENCE / "confirmation"),
    ]:
        details = pd.read_csv(
            folder / "audit.csv",
            keep_default_na=False,
            float_precision="round_trip",
        )
        details.insert(0, "study", dataset)
        audits.append(details)
    pd.concat(audits, ignore_index=True).to_csv(BASE / "diagnostics.csv", index=False)
    sensitivity = pd.read_csv(source / "cluster.csv", float_precision="round_trip")
    sensitivity[sensitivity.arm.isin(LABELS)].to_csv(
        BASE / "resampling.csv", index=False
    )
    results.to_csv(BASE / "results.csv", index=False)
    clocks.to_csv(
        BASE / "timings.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    comparisons.to_csv(BASE / "comparisons.csv", index=False)
    print(len(results), "method-case records and", len(clocks), "clock readings")
