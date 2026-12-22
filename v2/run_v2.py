"""One-click orchestrator for the refactored MinPI v2 empirical pipeline.

Usage examples (run from the MinPI repository root):
  1. Check environment & dataset checksums (<2s):
       python -B v2/run_v2.py check
  2. End-to-end smoke test (~15s, isolated in v2/outputs/smoke/):
       python -B v2/run_v2.py smoke --workers 2
  3. Quick 14-task signal & sample-size health check (~30s, S=empty & S=N only):
       python -B v2/run_v2.py audit --workers 8
  4. Full experiment suite + automatic result zip packaging:
       python -B v2/run_v2.py all --workers 8
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import importlib
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import zipfile

V2_DIR = Path(__file__).resolve().parent
ROOT = V2_DIR.parent
PY = [sys.executable, "-B", "-X", "utf8"]

REQUIRED_PACKAGES = (
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("pandas", "pandas"),
    ("scikit-learn", "sklearn"),
    ("lightgbm", "lightgbm"),
    ("matplotlib", "matplotlib"),
    ("PyYAML", "yaml"),
    ("joblib", "joblib"),
    ("threadpoolctl", "threadpoolctl"),
)


def _run_py(script_name: str, *extra_args: str) -> None:
    env = os.environ.copy()
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[k] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"
    cmd = [*PY, str(V2_DIR / script_name), *extra_args]
    print(">", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def _verify_repo_placement() -> None:
    """Ensure `v2/` was placed directly inside the original MinPI repository root."""
    required = [
        ROOT / "code" / "segment.py",
        ROOT / "code" / "commitment.py",
        ROOT / "data" / "raw",
        ROOT / "configs",
    ]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "目录位置错误 (Incorrect directory placement)!\n"
            f"当前 v2 所在父目录 {ROOT} 缺少原始仓库文件: {missing}\n"
            "请将收到的 `v2` 文件夹直接放入原始 `MinPI` 项目根目录下（即 `MinPI/v2/`，与 `code/`、`data/`、`configs/`、`paper/`、`icml/` 同级）后再运行。"
        )


def check_environment() -> None:
    _verify_repo_placement()
    print("=== Checking Python interpreter & required packages ===", flush=True)
    print("Python:", sys.version.replace("\n", " "), flush=True)
    missing = []
    for pkg_name, mod_name in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK] {pkg_name:<15} ({ver})", flush=True)
        except Exception as exc:
            print(f"  [MISSING] {pkg_name:<10} -> {exc}", flush=True)
            missing.append(pkg_name)
    if missing:
        raise RuntimeError(
            "Missing packages: "
            + ", ".join(missing)
            + "\nInstall via: pip install -r v2/requirements-v2.txt"
        )

    print("\n=== Verifying all 14 local dataset mirrors ===", flush=True)
    sys.path.insert(0, str(V2_DIR))
    from protocol import ALL_TASKS, load_unified_task

    for t in ALL_TASKS:
        X, y, _, info = load_unified_task(t, fraud_neg_ratio=4)
        print(
            f"  [OK] {t:<18} rows={len(y):>6} cols={X.shape[1]:>4} ({info['sampling']})",
            flush=True,
        )
    print("\nEnvironment and all 14 datasets verified successfully!", flush=True)


def package_results(out_root: Path, zip_path: Path) -> None:
    """Bundle Stage 1 caches, Stage 2/3 CSVs & locks, and Stage 4 LaTeX/figures into one zip."""
    if not out_root.exists():
        raise FileNotFoundError(f"Output directory not found: {out_root}")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    files_added = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for sub in ("stage1", "stage2", "stage3", "paper_assets"):
            folder = out_root / sub
            if not folder.exists():
                continue
            for f in sorted(folder.rglob("*")):
                if f.is_file() and not f.name.endswith(".tmp"):
                    rel = f.relative_to(out_root).as_posix()
                    zf.write(f, arcname=rel)
                    files_added += 1
    digest = sha256(zip_path.read_bytes()).hexdigest()
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(
        f"\nPackaged {files_added} result files -> {zip_path}\n"
        f"  Size   : {size_mb:.2f} MB\n"
        f"  SHA-256: {digest}",
        flush=True,
    )


def sync_paper_assets(assets_dir: Path) -> None:
    """Copy Stage 4 `.tex`/`.pdf` assets to `paper/` and `.tex`/`.png` assets to `icml/`."""
    _verify_repo_placement()
    if not assets_dir.exists():
        raise FileNotFoundError(
            f"Assets directory not found: {assets_dir}. Run `stage4` or `all` first."
        )
    paper_dir = ROOT / "paper"
    icml_dir = ROOT / "icml"
    import shutil

    copied_paper, copied_icml = 0, 0
    for f in sorted(assets_dir.iterdir()):
        if not f.is_file():
            continue
        if f.suffix in (".tex", ".pdf") and paper_dir.exists():
            shutil.copy2(f, paper_dir / f.name)
            copied_paper += 1
        if f.suffix in (".tex", ".png") and icml_dir.exists():
            shutil.copy2(f, icml_dir / f.name)
            copied_icml += 1
    print(
        f"Synced {copied_paper} files (.tex/.pdf) -> {paper_dir}\n"
        f"Synced {copied_icml} files (.tex/.png) -> {icml_dir}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "mode",
        choices=(
            "check",
            "smoke",
            "audit",
            "stage1",
            "stage2",
            "stage3",
            "stage4",
            "external",
            "paper-assets",
            "sync-assets",
            "package",
            "all",
        ),
        help="Execution stage.",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 4) - 1),
        help="Number of parallel worker processes (default: CPU cores - 1).",
    )
    ap.add_argument(
        "--fraud-neg-ratio",
        type=int,
        default=4,
        help="Negative:positive stratified undersampling ratio for credit_card_fraud (default: 4).",
    )
    ap.add_argument(
        "--min-n",
        type=int,
        default=350,
        help="Main pool minimum total sample size threshold (default: 350).",
    )
    ap.add_argument(
        "--min-delta-u",
        type=float,
        default=0.02,
        help="Main pool minimum full-model signal gain threshold (default: 0.02).",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute Stage 1 panels even if already cached.",
    )
    args = ap.parse_args()

    _verify_repo_placement()
    t0 = perf_counter()
    w_str = str(max(1, args.workers))
    out_root = V2_DIR / "outputs"

    if args.mode == "check":
        check_environment()

    elif args.mode == "audit":
        _run_py(
            "stage1_build_tables.py",
            "--audit-only",
            "--workers",
            w_str,
            "--fraud-neg-ratio",
            str(args.fraud_neg_ratio),
        )

    elif args.mode == "smoke":
        smoke_root = out_root / "smoke"
        s1 = smoke_root / "stage1"
        s2 = smoke_root / "stage2"
        s3 = smoke_root / "stage3"
        s4 = smoke_root / "paper_assets"
        _run_py(
            "stage1_build_tables.py",
            "--tasks",
            "breast_cancer",
            "diabetes",
            "wine",
            "--folds",
            "0",
            "--workers",
            w_str,
            "--out",
            str(s1),
            "--overwrite",
        )
        _run_py(
            "stage2_evaluate_rules.py",
            "--stage1",
            str(s1),
            "--out",
            str(s2),
            "--min-n",
            str(args.min_n),
            "--min-delta-u",
            str(args.min_delta_u),
        )
        _run_py(
            "stage3_simulations.py",
            "--n-seeds",
            "6",
            "--workers",
            w_str,
            "--out",
            str(s3),
        )
        _run_py(
            "stage4_tables_figures.py",
            "--stage2",
            str(s2),
            "--stage3",
            str(s3),
            "--out",
            str(s4),
        )
        print(f"\nSmoke test passed! Inspect test assets in: {s4}", flush=True)

    elif args.mode == "stage1":
        extra = ["--overwrite"] if args.overwrite else []
        _run_py(
            "stage1_build_tables.py",
            "--workers",
            w_str,
            "--fraud-neg-ratio",
            str(args.fraud_neg_ratio),
            *extra,
        )

    elif args.mode == "stage2":
        _run_py(
            "stage2_evaluate_rules.py",
            "--min-n",
            str(args.min_n),
            "--min-delta-u",
            str(args.min_delta_u),
        )

    elif args.mode == "stage3":
        _run_py("stage3_simulations.py", "--workers", w_str)

    elif args.mode == "stage4":
        _run_py("stage4_tables_figures.py")

    elif args.mode == "external":
        _run_py("build_external_table.py")

    elif args.mode == "paper-assets":
        _run_py("build_paper_v2_assets.py")

    elif args.mode == "sync-assets":
        sync_paper_assets(out_root / "paper_assets")

    elif args.mode == "package":
        package_results(out_root, out_root / "v2_results_for_paper.zip")

    elif args.mode == "all":
        check_environment()
        extra = ["--overwrite"] if args.overwrite else []
        _run_py(
            "stage1_build_tables.py",
            "--workers",
            w_str,
            "--fraud-neg-ratio",
            str(args.fraud_neg_ratio),
            *extra,
        )
        _run_py(
            "stage2_evaluate_rules.py",
            "--min-n",
            str(args.min_n),
            "--min-delta-u",
            str(args.min_delta_u),
        )
        _run_py("stage3_simulations.py", "--workers", w_str)
        _run_py("stage4_tables_figures.py")
        _run_py("build_external_table.py")
        _run_py("build_paper_v2_assets.py")
        package_results(out_root, out_root / "v2_results_for_paper.zip")

    print(f"\n[{args.mode}] finished in {perf_counter() - t0:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
