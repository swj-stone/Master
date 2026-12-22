"""Produce the manuscript figures and LaTeX rows from the locked analyses."""

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "analysis" / "regret"
P = ROOT / "paper"
INK = "#222222"
BLUE = "#215E8D"
GRID = "#d6d9dd"
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Liberation Serif",
            "STIXGeneral",
            "DejaVu Serif",
        ],
        "text.color": INK,
        "font.size": 9.5,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.labelcolor": INK,
        "axes.titlesize": 10,
        "axes.titlepad": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.linewidth": 0.55,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 0,
        "xtick.labelsize": 9,
        "axes.axisbelow": True,
    }
)
NAMES = {
    "segment": "Segment",
    "coupled": "Box",
    "two_views": "Endpoints",
    "joint": "Center",
    "minpi": "Threshold MinPI",
    "banzhaf": "Banzhaf",
    "order0": "Order zero",
    "bound": "Ordered bound",
    "best6": "Best six",
    "sfs": "Forward",
    "joint_first": "One view",
    "maximin": "Lower envelope",
    "shapley": "Shapley",
    "order1": "Order one",
    "loo": "Leave one out",
    "relaxed": "Size relaxation",
    "anchor": "Anchor",
    "no_penalty": "No penalty",
    "single_quota": "Single quota",
    "max_drop": "Max. drop",
    "neg_width": "Harmful width",
    "min_delta": "Min. difference",
    "random": "Uniform",
    "ridge_coef": "Ridge norm",
    "extra_trees": "Extra Trees",
    "mi": "Mutual information",
    "f_score": r"$F$ statistic",
}
TASKS = {
    "abalone": "Abalone",
    "diabetes": "Diabetes",
    "isolet": "ISOLET",
    "digits": "Digits",
    "gisette": "Gisette",
    "wine": "Wine",
    "credit_card_fraud": "Fraud",
    "madelon": "Madelon",
    "spambase": "Spambase",
    "breast_cancer": "Breast Cancer",
}


def save(fig, name):
    fig.savefig(P / (name + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(D / (name + ".png"), dpi=250, facecolor="white")
    plt.close(fig)


def benchmark_contrasts():
    """Five dependent rotations per data set. Average first, then jackknife tasks."""
    raw = pd.read_csv(D / "segment_folds.csv").query("study=='real'")
    folds = raw.pivot(index=["dataset", "fold"], columns="method", values="regret")
    assert folds.shape == (50, 27) and folds.groupby(level=0).size().eq(5).all()
    means = folds.groupby(level=0).mean()
    delta = means.rsub(means.segment, axis=0)
    omit = (delta.sum() - delta) / (len(delta) - 1)
    assert (delta.index == omit.index).all()
    for name in delta.index:
        assert np.allclose(omit.loc[name], delta.drop(name).mean(), rtol=0, atol=1e-13)
    paired = pd.concat(
        {"difference": delta.stack(), "without_task": omit.stack()}, axis=1
    )
    paired.reset_index().to_csv(D / "task_sensitivity.csv", index=False)
    return delta, omit


def boot():
    """Paired percentile intervals conditional on each Gaussian design."""
    rng = np.random.default_rng(731426)
    folds = pd.read_csv(D / "segment_folds.csv").query("batch=='fresh'")
    ref = (
        pd.read_csv(D / "segment_contrasts.csv")
        .query("metric=='regret'")
        .set_index(["study", "other"])
    )
    rows = []
    for design in ["independent", "substitutes"]:
        z = (
            folds[folds.study == design]
            .pivot(index="fold", columns="method", values="regret")
            .sort_index()
        )
        assert z.shape == (200, 23) and not z.isna().any().any()
        dif = z.rsub(z.segment, axis=0)
        vals = dif.to_numpy()
        n = len(vals)
        samples = np.empty((50000, len(dif.columns)))
        for start in range(0, len(samples), 500):
            # All methods from the same draw retain the same seed indices.
            indices = rng.integers(0, n, size=(500, n))
            counts = np.zeros((500, n), dtype=float)
            np.add.at(counts, (np.arange(500)[:, None], indices), 1)
            samples[start : start + 500] = counts @ vals / n
        lo, hi = np.quantile(samples, [0.025, 0.975], axis=0, method="linear")
        for i, name in enumerate(dif.columns):
            v = vals[:, i]
            obs = v.mean()
            se = v.std(ddof=1) / np.sqrt(n)
            loo = (v.sum() - v) / (n - 1)
            assert abs(obs - ref.loc[(design, name), "delta"]) < 1e-12
            assert abs(se - ref.loc[(design, name), "se"]) < 1e-12
            if name != "segment":
                rows.append(
                    dict(
                        study=design,
                        other=name,
                        n=n,
                        mean=obs,
                        se=se,
                        lower=lo[i],
                        upper=hi[i],
                        wins=(v < -1e-12).sum(),
                        ties=(abs(v) <= 1e-12).sum(),
                        losses=(v > 1e-12).sum(),
                        loo_min=loo.min(),
                        loo_max=loo.max(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(D / "paired_intervals.csv", index=False)
    return out.set_index(["study", "other"])


def tasks():
    delta, omit = benchmark_contrasts()
    idx = delta[["banzhaf", "joint"]].mean(axis=1).sort_values(ascending=False).index
    fig, axes = plt.subplots(
        1, 2, figsize=(5.5, 2.68), gridspec_kw={"width_ratios": [1.17, 1]}
    )
    fig.subplots_adjust(left=0.177, right=0.981, top=0.804, bottom=0.184, wspace=0.17)
    ys = np.arange(len(idx))
    defs = [("banzhaf", INK, "o", -0.214), ("joint", BLUE, "s", 0.214)]
    for col, (a, xs, title) in enumerate(
        zip(
            axes,
            [delta, omit],
            ["(a)  Individual datasets", "(b)  Mean after omission"],
        )
    ):
        a.set_ylim(9.57, -0.57)
        a.set_yticks(ys, [TASKS[k] for k in idx] if col == 0 else [])
        a.tick_params(axis="y", pad=5, labelsize=9)
        if col == 0:
            a.set_xlim(-2.85, 11.35)
            a.set_xticks([-2, 0, 2, 4, 6, 8, 10])
        else:
            a.set_xlim(-0.51, 1.1)
            a.set_xticks([-0.4, 0, 0.4, 0.8, 1.0])
            a.set_xticklabels(["−0.4", "0", "0.4", "0.8", "1.0"])
        for y in ys:
            a.axhline(y, color=GRID, lw=0.4, zorder=0)
        a.axvline(0, color=INK, ls=(0, (3, 2.4)), lw=0.78, zorder=1)
        for m, c, mark, off in defs:
            x = 1000 * xs.loc[idx, m].to_numpy()
            a.plot(
                x,
                ys + off,
                linestyle="none",
                marker=mark,
                ms=3.85 if mark == "o" else 3.65,
                color=c,
                mfc=c if mark == "o" else "white",
                mew=0.95,
                zorder=3,
            )
        a.set_title(title, loc="center", fontsize=9.45)
    handles = [
        Line2D(
            [0],
            [0],
            label=NAMES[m],
            marker=mark,
            markersize=4.4,
            color=c,
            markerfacecolor=c if mark == "o" else "white",
            lw=0,
            markeredgewidth=1,
        )
        for m, c, mark, _ in defs
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.566, 1.002),
        handletextpad=0.25,
        columnspacing=1.7,
        ncol=2,
        fontsize=9.4,
    )
    fig.text(
        0.58,
        0.018,
        r"Difference in test regret, Segment $-$ comparator  ($\times\,10^{-3}$)",
        ha="center",
        fontsize=9.7,
    )
    save(fig, "task-sensitivity")


def forest():
    vals = boot()
    # The first contrast is the prespecified one. The remaining close competitors
    # contextualize the magnitude and direction of its paired difference.
    comparators = ["coupled", "joint", "bound", "two_views"]
    designs = ["independent", "substitutes"]
    fig = plt.figure(figsize=(5.5, 2.59))
    ax = fig.add_axes([0.294, 0.191, 0.394, 0.704])
    ax.set(xlim=(-3.95, 0.72), ylim=(8.73, -0.69), xticks=[-3, -2, -1, 0], yticks=[])
    ax.axvline(0, color=INK, ls=(0, (3, 2.4)), lw=0.75)

    def txt(x, y, s, **kw):
        ax.text(x, y, s, transform=ax.get_yaxis_transform(), va="center", **kw)

    def num(v):
        return (
            f"{v:.3f}".replace("-", "−")
            if abs(v) > 0.0005
            else f"{v:.4f}".replace("-", "−")
        )

    for i, m in enumerate(comparators):
        y = 2.36 * i
        txt(-0.74, y + 0.45, NAMES[m], fontsize=9.3)
        for j, design in enumerate(designs):
            color = INK if not j else BLUE
            r = vals.loc[design, m]
            x, lo, hi = np.array([r["mean"], r.lower, r.upper]) * 1000
            assert -3.95 < lo <= x <= hi < 0.72
            pos = y + 0.9 * j
            txt(-0.162, pos, "0" if j == 0 else "0.95", fontsize=9.1, ha="center")
            ax.errorbar(
                x,
                pos,
                xerr=[[x - lo], [hi - x]],
                fmt="o" if not j else "s",
                color=color,
                ms=3.8 if not j else 3.55,
                mfc=color if not j else "white",
                mew=0.95,
                elinewidth=0.95,
                capsize=2.25,
                capthick=0.8,
                zorder=3,
            )
            txt(1.211, pos, num(x), fontsize=9.05, ha="right")
            txt(1.78, pos, f"[{num(lo)}, {num(hi)}]", fontsize=9.05, ha="right")
        if i < 3:
            ax.plot(
                [-0.74, 1.78],
                [y + 1.63, y + 1.63],
                color=GRID,
                lw=0.42,
                transform=ax.get_yaxis_transform(),
                clip_on=False,
                zorder=0,
            )
    txt(-0.74, -1.34, "Comparator", fontsize=9.35)
    txt(-0.162, -1.34, r"$\rho$", ha="center", fontsize=10.3)
    txt(0.5, -1.34, "Paired difference", fontsize=9.35, ha="center")
    txt(1.211, -1.34, "Mean", fontsize=9.35, ha="right")
    txt(1.78, -1.34, "95% interval", fontsize=9.35, ha="right")
    ax.plot(
        [-0.74, 1.78],
        [-0.73, -0.73],
        color=INK,
        lw=0.6,
        transform=ax.get_yaxis_transform(),
        clip_on=False,
    )
    fig.text(
        0.5,
        0.021,
        r"Difference in population regret, Segment $-$ comparator  ($\times\,10^{-3}$)",
        ha="center",
        fontsize=9.65,
    )
    save(fig, "simulation-contrasts")


def tables():
    data = pd.read_csv(D / "segment_macro.csv")
    real = data.query("study=='real'").set_index("method")
    assert set(real.index) == set(NAMES)
    fresh = data.query("batch=='fresh'").pivot(
        index="method", columns="study", values="regret"
    )
    view = real[["regret", "hv"]].join(fresh)
    main = []
    for m in ("minpi", "banzhaf", "joint", "two_views", "coupled", "segment"):
        label = NAMES[m] if m != "segment" else r"\textbf{Segment}"
        values = [label]
        for c in ("regret", "hv", "independent", "substitutes"):
            ref = view[c].max() if c == "hv" else view[c].min()
            num = f"{view.loc[m, c]:.5f}" if c == "hv" else f"{view.loc[m, c]:.6f}"
            values.append(
                r"\textbf{" + num + "}" if abs(ref - view.loc[m, c]) <= 1e-12 else num
            )
        main.append(" & ".join(values) + r" \\")
    (P / "headline.tex").write_text("\n".join(main) + "\n", encoding="ascii")
    cols = ["regret", "hv", "igd_plus", "auc", "r2", "segment_risk", "box"]
    best = {
        c: (real[c].max() if c in ("hv", "auc", "r2") else real[c].min()) for c in cols
    }
    lines = []
    for key in real.sort_values("regret").index:
        r = real.loc[key]
        vals = []
        for c in cols:
            v = (
                r[c] * 1000
                if c in ("regret", "segment_risk", "box", "igd_plus")
                else r[c]
            )
            s = (
                f"{v:.3f}"
                if c in ("regret", "segment_risk", "box", "igd_plus")
                else f"{v:.5f}"
            )
            vals.append(r"\textbf{" + s + "}" if abs(r[c] - best[c]) < 1e-12 else s)
        label = (
            NAMES[key]
            if key not in ["segment", "coupled"]
            else r"\textbf{" + NAMES[key] + "}"
        )
        lines.append(" & ".join([label, *vals]) + r" \\")
    (P / "real-regret.tex").write_text("\n".join(lines) + "\n", encoding="ascii")
    d = pd.read_csv(D / "segment_contrasts.csv").query("metric=='regret'")
    lines = []
    for m in ["segment", "coupled", "two_views", "joint", "bound", "order1", "minpi"]:
        row = [NAMES[m]]
        for study in ["independent", "substitutes"]:
            r = data.query("batch=='fresh' and study==@study and method==@m").iloc[0]
            c = d.query("study==@study and other==@m").iloc[0]
            row.extend(
                [
                    f"{r.regret * 1000:.3f}",
                    f"{c.q90 * 1000:.3f}",
                    f"{r.hv:.5f}",
                    f"{r.r2:.5f}",
                ]
            )
        lines.append(" & ".join(row) + r" \\")
    (P / "population-regret.tex").write_text("\n".join(lines) + "\n", encoding="ascii")


if __name__ == "__main__":
    forest()
    tasks()
    tables()
