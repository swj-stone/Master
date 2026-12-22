"""Run MinPI benchmark experiments and generate reports."""

from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import zipfile

# Allow both "python -m experiment" and "python experiment/run.py".
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment.paths import (
    BASELINES_DIR,
    DIAGNOSTICS_DIR,
    EVALUATION_DIR,
    PAPER_ASSETS_DIR,
    RESULT_DIR,
    ROOT,
    SCORES_DIR,
    SIMULATIONS_DIR,
    SMOKE_DIR,
    SUPPLEMENTARY_DIR,
)

COMMANDS = {
    "prepare-data": "Acquire the ten local CSVs and verify their checksums",
    "check": "Verify Python dependencies and the 14 datasets",
    "smoke": "Run three small tasks and six seeds in result/smoke",
    "audit": "Fit just the empty and full models to check task suitability",
    "fit": "Fit and cache subset scores",
    "evaluate": "Lock validation decisions and evaluate deletion and nomination rules",
    "supplementary": "Compute threshold sensitivity and alternative withdrawal references",
    "simulate": "Run the paired simulations",
    "diagnostics": "Render diagnostic plots and tables",
    "external": "Compare SBE, PFI and ShapG with the proposed rules",
    "paper-assets": "Rebuild manuscript figures and tables in result/paper_assets",
    "package": "Bundle the available results, excluding smoke tests",
    "verify": "Check ten paper tables and the external baselines on matching folds",
    "all": "Run the full pipeline including external baselines and reports",
}
STAGE_ALIASES = {
    "stage1": "fit",
    "stage2": "evaluate",
    "stage3": "simulate",
    "stage4": "diagnostics",
}
CORE_IMPORTS = (
    "numpy",
    "scipy",
    "pandas",
    "sklearn",
    "lightgbm",
    "matplotlib",
    "yaml",
    "joblib",
    "threadpoolctl",
)
BASELINE_IMPORTS = ("networkx", "loguru", "shapG")
RESULT_FOLDERS = (
    SCORES_DIR,
    EVALUATION_DIR,
    SIMULATIONS_DIR,
    SUPPLEMENTARY_DIR,
    BASELINES_DIR,
    DIAGNOSTICS_DIR,
    PAPER_ASSETS_DIR,
)
PUBLISHED_TABLES = (
    "rows-joint", "rows-nomination", "tasks", "detail-joint", "detail-nomination",
    "parts", "quotas", "triple", "external-baselines", "simulation", "compare-ref",
)


def run_module(name: str, *args: str | Path) -> None:
    env = os.environ.copy()
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[key] = "1"
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    command = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        "-m",
        f"experiment.{name}",
        *map(str, args),
    ]
    print(">", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def check_imports(names: tuple[str, ...], *, required: bool = True) -> None:
    errors = []
    for name in names:
        try:
            importlib.import_module(name)
        except (ImportError, OSError) as exc:
            errors.append(f"{name} ({exc})")
    if errors:
        message = (
            ", ".join(errors)
            + "\nInstall dependencies with python -m pip install -r requirements.txt"
        )
        if required:
            raise SystemExit("Missing experiment dependencies: " + message)
        print("External baselines are unavailable: " + message, file=sys.stderr)


def check_environment(fraud_ratio: int) -> None:
    check_imports(CORE_IMPORTS)
    from experiment.benchmarks.protocol import ALL_TASKS, load_unified_task

    for task in ALL_TASKS:
        x, y, _, info = load_unified_task(task, fraud_neg_ratio=fraud_ratio)
        print(
            f"  {task:<18} rows={len(y):>6} columns={x.shape[1]:>4} ({info['sampling']})"
        )
    print(f"Verified {len(ALL_TASKS)} datasets.", flush=True)


def package_results() -> Path:
    files = [
        path
        for folder in RESULT_FOLDERS
        for path in sorted(folder.rglob("*"))
        if path.is_file() and not path.is_symlink() and not path.name.endswith(".tmp")
    ]
    if not files:
        raise SystemExit("No results found. Run an experiment before packaging.")
    archive = RESULT_DIR / "experiment_results.zip"
    temporary = archive.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(RESULT_DIR).as_posix())
    temporary.replace(archive)
    print(f"Packaged {len(files)} files in {archive}")
    return archive


def verify_results(*, published: bool = False) -> None:
    """Compare table rows at publication precision, independent of line endings."""
    archive = RESULT_DIR / "experiment_results.zip"
    if not archive.is_file():
        raise SystemExit(f"Missing {archive}. Run python -m experiment all first.")
    errors = []
    with zipfile.ZipFile(archive) as bundle:
        for table in PUBLISHED_TABLES:
            filename = f"{table}.tex"
            key = f"{PAPER_ASSETS_DIR.name}/{filename}"
            if key not in bundle.namelist():
                errors.append(f"Missing {key} in the archive")
                continue
            reference = ROOT / "paper" / filename
            if table == "external-baselines" and not published:
                reference = ROOT / "experiment" / "tests" / "fixtures" / filename
                print("Table A7 uses the same-fold reference. PFI and ShapG differ from the paper.")
            expected = reference.read_text(encoding="utf-8")
            actual = bundle.read(key).decode("utf-8")
            if actual.split() != expected.split():
                errors.append(f"{key} differs from {reference.relative_to(ROOT).as_posix()}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Verified {len(PUBLISHED_TABLES)} tables in {archive}.")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiment",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(
            f"  {name:<14} {help_text}" for name, help_text in COMMANDS.items()
        ),
    )
    parser.add_argument(
        "command",
        type=lambda s: STAGE_ALIASES.get(s, s),
        choices=tuple(COMMANDS),
        metavar="COMMAND",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 4) - 1),
        help="Number of parallel worker processes",
    )
    parser.add_argument(
        "--fraud-neg-ratio",
        type=int,
        default=4,
        help="Fraud task negative-to-positive ratio",
    )
    parser.add_argument(
        "--min-n", type=int, default=350, help="Minimum size for the main task pool"
    )
    parser.add_argument(
        "--min-delta-u", type=float, default=0.02, help="Minimum full-model signal gain"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Recompute cached subset scores"
    )
    parser.add_argument(
        "--published", action="store_true",
        help="For verify, compare Table A7 with the paper's original rows as well",
    )
    args = parser.parse_args()
    if args.published and args.command != "verify":
        parser.error("--published applies to verify")
    if args.workers < 1:
        parser.error("--workers must be positive")
    start = perf_counter()
    command = args.command
    workers = ("--workers", str(args.workers))
    fraud = ("--fraud-neg-ratio", str(args.fraud_neg_ratio))
    cutoffs = ("--min-n", str(args.min_n), "--min-delta-u", str(args.min_delta_u))

    if command == "prepare-data":
        run_module("benchmarks.prepare_data")
    if command in {"external", "all", "check"}:
        check_imports(BASELINE_IMPORTS, required=command != "check")
    if command in {"check", "all"}:
        check_environment(args.fraud_neg_ratio)
    if command == "audit":
        run_module("fit_subsets", "--audit-only", *workers, *fraud)
    if command == "smoke":
        scores = SMOKE_DIR / SCORES_DIR.name
        evaluation = SMOKE_DIR / EVALUATION_DIR.name
        simulations = SMOKE_DIR / SIMULATIONS_DIR.name
        run_module(
            "fit_subsets",
            "--tasks",
            "breast_cancer",
            "diabetes",
            "wine",
            "--folds",
            "0",
            "--overwrite",
            "--out",
            scores,
            *workers,
        )
        run_module("evaluate_rules", "--scores", scores, "--out", evaluation, *cutoffs)
        run_module("simulations", "--n-seeds", "6", "--out", simulations, *workers)
        run_module(
            "reports.diagnostics",
            "--evaluation",
            evaluation,
            "--simulations",
            simulations,
            "--out",
            SMOKE_DIR / DIAGNOSTICS_DIR.name,
        )
        print(f"Smoke test passed. See {SMOKE_DIR}")
    if command in {"fit", "all"}:
        extra = ["--overwrite"] if args.overwrite else []
        run_module("fit_subsets", *workers, *fraud, *extra)
    if command in {"evaluate", "all"}:
        run_module("evaluate_rules", *cutoffs)
    if command in {"supplementary", "all"}:
        run_module("reports.supplementary")
    if command in {"simulate", "all"}:
        run_module("simulations", *workers)
    if command in {"diagnostics", "all"}:
        run_module("reports.diagnostics")
    if command in {"external", "all"}:
        run_module("baselines.compare_methods", *workers, *fraud)
    if command in {"paper-assets", "all"}:
        run_module("reports.paper_assets")
    if command in {"package", "all"}:
        package_results()
    if command == "verify":
        verify_results(published=args.published)
    print(f"{command} finished in {perf_counter() - start:.2f}s.")


if __name__ == "__main__":
    main()
