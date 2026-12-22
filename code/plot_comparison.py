"""Generate paper table rows and fold ranges from report_comparison.py outputs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "analysis" / "comparison"
PAPER = ROOT / "paper"
LABELS = {
    "spambase": "Spambase",
    "madelon": "Madelon",
    "isolet": "ISOLET",
    "gisette": "Gisette",
    "credit_card_fraud": "Fraud",
    "abalone": "Abalone",
    "breast_cancer": "Breast cancer",
    "wine": "Wine",
    "diabetes": "Diabetes",
    "digits": "Digits",
}
METHODS = {
    "plain": "Direct search",
    "minpi": "Original MinPI",
    "f_score": "Univariate $F$",
    "mi": "Mutual information",
    "ridge_coef": "Ridge magnitude",
    "extra_trees": "ExtraTrees",
    "sfs": "Forward selection",
    "anchor": "MinPI with anchors",
    "no_penalty": "No penalty",
    "single_quota": "Single quota",
    "max_drop": "Largest drop",
}


def main():
    df = pd.read_csv(DATA / "macro.csv").set_index(["cohort", "method"])
    diffs = pd.read_csv(DATA / "paired.csv")
    rows = []
    for method, label in METHODS.items():
        if method in ("f_score", "anchor", "no_penalty"):
            rows.append(r"\midrule")
        cells = [label]
        for cohort in ("original", "additional"):
            rec = df.loc[cohort, method]
            base = df.loc[cohort, "minpi"].test_hv
            delta = 1000 * (rec.test_hv - base)
            cells.extend(
                [
                    f"{rec.initial_hv:.5f}"
                    if method in ("f_score", "mi", "ridge_coef", "extra_trees")
                    else r"---",
                    f"{rec.test_hv:.5f}",
                    "$" + format(delta, "+.2f") + "$"
                    if method != "minpi"
                    else r"$0.00$",
                ]
            )
        rows.append(" & ".join(cells) + r" \\")
    (PAPER / "selectors.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.linewidth": 0.5,
            "axes.edgecolor": "#4d5768",
            "axes.labelcolor": "#26374a",
            "xtick.color": "#344555",
            "ytick.color": "#344555",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.87), sharey=True)
    fig.subplots_adjust(top=0.88, bottom=0.18, left=0.182, right=0.98, wspace=0.18)
    for ax, control, title in zip(
        axes,
        ("minpi", "no_penalty"),
        ("(a)  Relative to original MinPI", "(b)  Effect of the penalty"),
    ):
        data = diffs[diffs.comparator == control].set_index("dataset")
        ax.axvline(0, c="#49576a", lw=0.65, ls="--")
        ax.axhline(5.5, c="#abb1bc", lw=0.75)
        for j, name in enumerate(LABELS):
            rec = data.loc[name]
            color = "#116b71" if j < 6 else "#ae4d1b"
            ax.plot([rec.min_fold * 1000, rec.max_fold * 1000], [j, j], c=color, lw=1.1)
            ax.plot(rec.delta * 1000, j, "o" if j < 6 else "s", color=color, ms=4)
        ax.set_title(title, fontsize=8.5, loc="left", pad=8)
        ax.set_ylim(9.6, -0.6)
        ax.set_yticks(range(10), labels=LABELS.values())
        ax.tick_params(axis="y", length=0)
        ax.locator_params(axis="x", nbins=5)
        ax.set_xlabel(r"Test hypervolume difference ($\times 10^{-3}$)")
    fig.savefig(PAPER / "paired.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
