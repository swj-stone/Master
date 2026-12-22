"""Build a portable score-level replay package without raw records or caches."""

import ast
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
# Keep the pre-v2 manuscript and its tables together in the legacy replay ZIP.
PAPER = ROOT / "paper-before-v2"
if not PAPER.is_dir():
    PAPER = ROOT / "paper"
DEST = ROOT / "MinPI-research.zip"
TEX = """ref-curves.pdf ref-curves.png ref-tasks.tex ref-panels.tex ref-details.tex
declarations.tex icml-review.pdf
nom-curves.pdf nom-curves.png nom-main.tex nom-sweep.tex nom-tasks.tex nom-details.tex
review-details.tex review-ep.tex review-matrix.tex review-time.tex
review-effects.tex review-nominees.tex review-quotas.tex dispatch-regret.pdf dispatch-regret.png dispatch-cost.pdf dispatch-cost.png
dispatch-main.tex dispatch-tasks.tex dispatch-contrasts.tex dispatch-mix.tex
dispatch-backup.tex dispatch-sim.tex dispatch-details.tex
main.tex abstract.tex commitment.tex solvers.tex regret-study.tex
cohort-regret.pdf cohort-regret.png conditional-cost.pdf conditional-cost.png
cohort-main.tex cohort-certs.tex cohort-datasets.tex cohort-mechanism.tex
cohort-mixes.tex cohort-ranks.tex cohort-regimes.tex cohort-tasks.tex
main.pdf supplement.tex supplement.pdf full-comparison.tex
identification.tex linear-proof.tex regret-details.tex icomp2026_conference.sty
icomp2026_conference.bst icomp2026_conference.bib natbib.sty fancyhdr.sty
baselines.bib regret.bib availability.bib"""
SCRIPTS = """nom_audit nom_shares nom_figures nom_identify nom_sweep nom_archive nom_tasks
test_nom_sweep test_nom_tasks test_nom_identify
review_tables review_audit review_decomposition review_endpoints review_mechanism review_quota review_ties review_transfer
test_review_decomposition test_review_endpoints test_review_mechanism test_review_quota test_review_ties
dispatch_freeze dispatch_study dispatch_figures dispatch_score
dispatch_fit dispatch_menu dispatch_sim dispatch_audit test_dispatch_menu test_dispatch_fit
test_dispatch_score test_dispatch_sim test_dispatch_audit cohort_fit cohort_score cohort_study cohort_time cohort_audit cohort_mechanism
cohort_figures cohort_bound cohort_freeze test_cohort_study test_cohort_score test_cohort_bound
commitment box_regret segment segment_diagnostics regret_profile regret_figures regret_browser
run_regret report_regret regret_sim regret_real followup audit_regret audit_segment
choice_example time_choices time_gap score_six extra_six test_segment test_box_regret
test_commitment test_availability test_fronts test_game test_anchor test_rankers
test_utility package_regret"""

README = """# MinPI

[Paper](paper/main.pdf) · [Supplement](paper/supplement.pdf) · [Source](paper/main.tex) · [Anonymous review draft](paper/icml-review.pdf)

## Reference after withdrawal

[Study and replication notes](analysis/reference/README.md) · [Design](analysis/reference/PLAN.md) · [Exact examples](analysis/reference/matching/certificate.json) · [Paired comparisons](analysis/reference/comparison/contrasts.csv) · [Task results](analysis/reference/comparison/tasks.csv) · [Controls](analysis/reference/controls/README.md)

Extract the archive into a fresh directory and run the commands from its root.
Use the Python environment described in the [original experiment](analysis/dispatch/README.md)
and pytest for the tests. Leave assertions enabled and preserve the original line
endings. Exact hashes can depend on software versions and floating-point arithmetic.

Verify the supplied results first. The audit checks the stored evidence and
recomputes statistical summaries from the archived scores.

```sh
python -B code/ref_audit.py
python -B -m pytest -q -p no:cacheprovider code/test_ref_match.py code/test_ref_risk.py code/test_ref_screen.py code/test_ref_extension.py
```

To replay the comparison, use a working copy. The lock step recomputes validation
choices and checks them against the archived lock before external scoring. The
study uses 6,000 simulated panels regenerated from seeds and 140 benchmark panels
replayed from score tables. Raw observations are excluded. The controls and
summary scripts rewrite their CSV outputs. The final audit checks them against
the original evidence.

```sh
python -B code/ref_match.py
python -B code/ref_study.py lock --workers 5
python -B code/ref_study.py report --workers 5
python -B code/ref_controls.py
python -B code/ref_summary.py
python -B code/ref_audit.py
```

## Manuscripts

The figures and LaTeX tables are included. See the [study notes](analysis/reference/README.md)
for the reference plots and tables. Run `python -B code/dispatch_figures.py`
to rebuild the main and supplementary curves and their table rows. To compile the separate paper and supplement,
run `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex supplement.tex`
from `paper/` with TeX Live and latexmk installed.

Only the anonymous review PDF is intended for anonymous reading. The archive
contains author information. Rebuilding that PDF also requires Poppler utilities
on PATH and the external [ICML 2027 style archive](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip).
Save the original ZIP as `tmp/ref-style/icml2027.zip` under the extracted root
or pass its path with `--style`. The script verifies the template checksum.
Run `python -B code/ref_icml.py` from the root. The combined draft is written
to `tmp/ref-style/icml-review.pdf`.

## Earlier studies

[Nomination](analysis/nomination/README.md) · [Conditional comparisons](analysis/review/README.md) · [Primary design](analysis/dispatch/PLAN.md) · [Primary results](analysis/dispatch/panel_summary.csv)

Earlier grouped experiments and screened panels are in `analysis/cohorts/` and `analysis/regret/`.
"""


def dependencies():
    paths = {f.stem: f for f in (ROOT / "code").glob("*.py")}
    pending = SCRIPTS.split()
    pending.extend(k for k in paths if k.startswith(("ref_", "test_ref")))
    seen = set()
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        seen.add(key)
        path = paths[key]
        yield path
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.ImportFrom) and node.module in paths:
                pending.append(node.module)
            if isinstance(node, ast.Import):
                pending.extend(q.name for q in node.names if q.name in paths)


def collect():
    yield from dependencies()
    for name in TEX.split():
        yield PAPER / name
    for study in ("reference", "nomination", "review"):
        folder = ROOT / "analysis" / study
        yield folder / "README.md"
        for f in folder.rglob("*"):
            if f.is_file() and f.suffix in {".json", ".csv", ".md", ".sha256"}:
                yield f
    for f in (ROOT / "analysis" / "dispatch").rglob("*"):
        if f.is_file() and f.suffix in {".json", ".csv", ".jsonl", ".md", ".sha256", ".npy"}:
            yield f
    cohorts = ROOT / "analysis" / "cohorts"
    for f in cohorts.rglob("*"):
        if f.is_file() and f.suffix in {".json", ".md", ".csv", ".sha256"}:
            yield f
    study = ROOT / "analysis" / "regret"
    for ext in (
        "*.json",
        "*.md",
        "*.csv",
        "task-sensitivity.png",
        "simulation-contrasts.png",
        "*.html",
    ):
        yield from study.rglob(ext)
    for f in study.joinpath("real").glob("*.json"):
        task, fold = f.stem.rsplit("-", 1)
        for name in ("plan.json", "outcomes.json"):
            yield ROOT / "analysis" / "index" / task / fold / name
    for name in ("orders.json", "predictions.csv"):
        yield ROOT / "analysis" / "all_metrics" / name


if __name__ == "__main__":
    files = sorted(set(collect()))
    assert all(p.is_file() and p.resolve().is_relative_to(ROOT) for p in files)
    with ZipFile(DEST, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("README.md", README)
        for path in files:
            name = path.relative_to(ROOT).as_posix()
            if path.parent == PAPER:
                z.write(path, f"paper/{path.name}")
            elif path.name == "README.md":
                z.writestr(name, path.read_bytes().replace(b"../../paper-before-v2/", b"../../paper/"))
            else:
                z.write(path, name)
    with ZipFile(DEST) as z:
        assert z.testzip() is None
        print(len(z.namelist()), "files,", DEST.stat().st_size, "bytes")
