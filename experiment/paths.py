"""Project paths, independent of the caller's working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "result"
SCORES_DIR = RESULT_DIR / "subset_scores"
EVALUATION_DIR = RESULT_DIR / "rule_evaluation"
SIMULATIONS_DIR = RESULT_DIR / "simulations"
SUPPLEMENTARY_DIR = RESULT_DIR / "supplementary"
BASELINES_DIR = RESULT_DIR / "baselines"
DIAGNOSTICS_DIR = RESULT_DIR / "diagnostics"
PAPER_ASSETS_DIR = RESULT_DIR / "paper_assets"
SMOKE_DIR = RESULT_DIR / "smoke"
