"""Recompute the benchmark inputs to Tables A5 and A9 without fitting new models."""

from experiment.paths import EVALUATION_DIR, SCORES_DIR, SUPPLEMENTARY_DIR
from experiment.reports.cross_reference import cross_reference_panels
from experiment.reports.quota import quota_panels


def main() -> None:
    SUPPLEMENTARY_DIR.mkdir(parents=True, exist_ok=True)
    for filename, compute in (
        ("quota_panels.csv", quota_panels),
        ("cross_reference_panels.csv", cross_reference_panels),
    ):
        rows = compute(SCORES_DIR, EVALUATION_DIR)
        target = SUPPLEMENTARY_DIR / filename
        rows.to_csv(target, index=False, lineterminator="\n")
        print(f"Wrote {len(rows)} rows to {target}", flush=True)


if __name__ == "__main__":
    main()
