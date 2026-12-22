"""Generate the numerical table bodies and figure for the LaTeX manuscript."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE, PAPER = ROOT / "analysis", ROOT / "paper"
NAMES = {
    "spambase": "Spambase",
    "madelon": "Madelon",
    "isolet": "ISOLET",
    "gisette": "Gisette",
    "credit_card_fraud": "Fraud",
    "abalone": "Abalone",
}


def save(key, rows):
    text = "\n".join(" & ".join(map(str, values)) + r" \\" for values in rows)
    (PAPER / (key + ".tex")).write_text(text + "\n", encoding="utf-8")


def signed(x):
    return "$" + format(1000 * x, "+.2f") + "$" if abs(x) > 0.000005 else "$0.00$"


def main():
    d = pd.read_csv(BASE / "deletion.csv")
    w = pd.read_csv(BASE / "witnesses.csv")
    h = pd.read_csv(BASE / "hypervolume.csv")
    speed = json.loads((BASE / "speed.json").read_text())["medians"]
    rows = []
    for name, methods in speed.items():
        values = []
        for method in ["independent", "lazy", "paths"]:
            m = methods[method]
            values += [m["fits"], f"{m['wall_s']:.2f}"]
        rows.append([NAMES[name], *values])
    save("runtime", rows)
    ds = d.query("method=='minpi' and alpha==0.95 and track=='exact'")
    ws = w.query("alpha==0.95 and track=='exact'")
    rows = []
    for name, label in NAMES.items():
        z = ds[ds.dataset == name]
        a = ws[ws.dataset == name]
        rows.append(
            [
                label,
                len(a),
                int(a.repeats.sum()),
                int(z.active.sum()),
                int(z.breach.sum()),
                int(z.lost.sum()),
                f"{100 * z.compression.mean():.1f}",
                signed(z.delta.mean()),
            ]
        )
    save("panels", rows)
    rows = []
    for name, label in NAMES.items():
        v = h[h.dataset == name].set_index("method")
        rows.append(
            [
                label,
                f"{v.loc['paths', 'hv']:.4f}",
                *[
                    signed(v.loc[m, "diff"])
                    for m in (
                        "minpi",
                        "min_delta",
                        "shapley",
                        "random",
                        "loo_auto",
                        "plain",
                    )
                ],
            ]
        )
    save("search", rows)
    rows = []
    for method, label in [
        ("minpi", "MinPI"),
        ("min_delta", "Minimum"),
        ("shapley", "Shapley"),
        ("banzhaf", "Banzhaf"),
        ("loo", "Leave-one-out"),
        ("random", "Random"),
    ]:
        z = d[(d.method == method) & (d.alpha == 0.95) & (d.track == "exact")]
        assert len(z) == 30
        vals = [100 * z[k].mean() for k in ("active", "breach", "compression", "lost")]
        rows.append([label, *[f"{v:.1f}" for v in vals], f"{1000 * z.loss.mean():.2f}"])
    save("controls", rows)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.55,
            "axes.edgecolor": "#526071",
            "axes.labelcolor": "#26374a",
            "xtick.color": "#344555",
            "ytick.color": "#344555",
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.32))
    fig.subplots_adjust(top=0.86, bottom=0.22, left=0.089, right=0.98, wspace=0.58)
    xs = [1, 2, 4, 8, 16, 32, 64]
    for t, label, c, marker in [
        ("exact", "Ridge", "#116b71", "o"),
        ("tree", "Tree", "#ac4618", "s"),
    ]:
        subset = w[(w.alpha == 0.95) & (w.track == t)]
        for law, text, style in [
            ("permutation", "path", "-"),
            ("uniform", "subset", "--"),
        ]:
            ys = [100 * subset[f"{law}_{j}"].mean() for j in xs]
            a.plot(
                xs,
                ys,
                style,
                color=c,
                marker=marker,
                markersize=2.7,
                lw=1.2,
                label=label + ", " + text,
            )
    a.set(
        xscale="log",
        ylim=(0, 100),
        yticks=[0, 25, 50, 75, 100],
        xlabel="Draws per feature",
        ylabel="Expected recovery (%)",
    )
    a.set_xticks(xs, labels=xs)
    a.minorticks_off()
    a.set_title("(a)  Witness discovery", loc="left", fontsize=9)
    a.grid(axis="y", color="#dedfe4", lw=0.5)
    a.legend(
        frameon=False,
        fontsize=6.5,
        loc="upper left",
        handlelength=1.7,
        borderaxespad=0.1,
        labelspacing=0.15,
        handletextpad=0.4,
    )
    b.axvline(0, color="#777777", lw=0.65, ls="--")
    for j, name in enumerate(NAMES):
        v = h[(h.dataset == name) & (h.method == "minpi")].iloc[0]
        b.plot([1000 * v.low, 1000 * v.high], [j, j], color="#677688", lw=1.3)
        b.plot(1000 * v["diff"], j, "o", color="#116b71", ms=4.5)
    b.set_yticks(range(6), labels=NAMES.values())
    b.set_ylim(5.55, -0.55)
    b.set_xlabel(r"MinPI $-$ Paths ($\times 10^{-3}$)")
    b.set_title("(b)  Test hypervolume", loc="left", fontsize=9)
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y", length=0)
    fig.savefig(PAPER / "diagnostics.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
