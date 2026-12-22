"""Regenerate all new tables and figures from frozen outputs."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from cohort_figures import GRID, INK, BLUE, RED, LABELS, TASKS, table, save
from dispatch_study import ROOT, read, digest, costs
from review_tables import component_rows, figure_labels, write_review

NAMES = dict(
    LABELS, robust_banzhaf="Robust Banzhaf", single="Singleton", uniform="Uniform"
)
ORDER = [
    "segment",
    "joint",
    "banzhaf",
    "robust_banzhaf",
    "two_views",
    "coupled",
    "shapley",
    "min_delta",
    "minpi",
    "single",
    "uniform",
]
NOM = {
    "p1": "Worst conditional",
    "p0": "Initial",
    "mean": "Mean conditional",
    "single": "Singleton",
    "banzhaf": "Banzhaf",
    "center": "Center conditional",
    "uniform": "Uniform",
}


def num(x):
    return f"{x * 1000:.3f}"


def signed(x):
    return "$" + num(x) + "$"


def output(p, b, s, c):
    write_review()
    components = component_rows()
    a = []
    for m in ORDER:
        r = p.loc["pc", "policy", m]
        a.append(
            [
                NAMES[m],
                num(r["mean"]),
                num(r["median"]),
                num(r.se) if m != "segment" else "---",
                f"{int(r.wins)}/{int(r.ties)}/{int(r.losses)}"
                if m != "segment"
                else "---",
                num(components.loc[m, "attainable"]),
                num(components.loc[m, "choice"]),
                num(p.loc["pc", "oracle", m]["mean"]),
                num(p.loc["pc", "fixed", m]["mean"]),
                num(p.loc["random", "policy", m]["mean"]),
            ]
        )
    table("dispatch-main", a)
    table(
        "dispatch-backup",
        [
            [label]
            + [
                num(b.loc[g, k, m]["mean"])
                for g in ["pc", "random"]
                for k in ["oracle", "policy"]
            ]
            + [
                num(s.loc[g, k, m]["mean"])
                for g in ["independent", "correlated"]
                for k in ["opportunity", "policy"]
            ]
            for m, label in NOM.items()
        ],
    )
    table(
        "dispatch-sim",
        [
            [label]
            + [
                signed(c.loc["correlated", k, m][z])
                for k in ["opportunity", "policy"]
                for z in ["delta", "se", "low", "high"]
            ]
            for m, label in list(NOM.items())[1:]
        ],
    )
    tasks = pd.read_csv(ROOT / "panel_tasks.csv").set_index(
        ["regime", "dataset", "method"]
    )
    table(
        "dispatch-tasks",
        [
            [label] + [num(tasks.loc["pc", d, m].policy) for m in ORDER]
            for d, label in TASKS.items()
        ],
    )
    table(
        "dispatch-mix",
        [
            [NAMES[m]]
            + [
                num(p.loc["pc", k, m]["mean"])
                for k in ["validation", "start", "mid", "end"]
            ]
            + [
                num(p.loc["pc", "policy", m][subset])
                for subset in ["classification", "regression"]
            ]
            + [num(p.loc[g, "policy", m]["mean"]) for g in ["hard", "soft", "iid"]]
            for m in ORDER
        ],
    )
    table(
        "dispatch-contrasts",
        [
            [NAMES[m]]
            + [signed(p.loc["pc", "policy", m][k]) for k in ["diff", "lo975", "hi975"]]
            + [
                signed(p.loc["pc", metric, m][k])
                for metric in ["oracle", "fixed"]
                for k in ["diff", "lo95", "hi95"]
            ]
            for m in ORDER[1:4]
        ],
    )


def workload(p):
    """Average each fixed workload using the same frozen actions and predictors as Table 1."""
    from segment import _layout

    pairs, masks, starts, w = _layout(8, 2)
    values = []
    for file in sorted((ROOT / "decisions").glob("*.json")):
        record = read(file)
        plan = record["regimes"]["pc"]
        data = read(ROOT / "external" / file.name)["regimes"]["pc"]
        a, b = map(np.asarray, (data["first"], data["second"]))
        for j in range(5):
            # Keep the same budget model until the next exact rational switch.
            v = ((4 - j) * a + j * b) / 4
            levels = np.maximum.reduceat(v[masks], starts, axis=1)
            bench = (np.maximum.accumulate(levels, axis=1) @ w).max()
            for m in ["segment", "joint", "banzhaf"]:
                losses = []
                for d in plan["chosen"][m]:
                    menu = plan["menus"][str(d)]
                    win = next(ids for x, y, ids in reversed(menu) if x * 4 <= j * y)
                    losses.append(bench - v[win] @ w)
                values.append(
                    (record["dataset"], record["fold"], m, j / 4, np.mean(losses))
                )
    x = pd.DataFrame(values, columns=["task", "fold", "method", "share", "regret"])
    assert x.task.nunique() == 10 and x.groupby("task").fold.nunique().eq(5).all()
    y = (
        x.groupby(["task", "method", "share"])
        .regret.mean()
        .groupby(["method", "share"])
        .mean()
        .unstack()
    )
    for method, row in y.iterrows():
        for t, key in [(0, "start"), (0.5, "mid"), (1, "end")]:
            np.testing.assert_allclose(
                row[t], p.loc["pc", key, method]["mean"], atol=1e-12, rtol=0
            )
    return y * 1000


def panels(p):
    fig = plt.figure(figsize=(6.35, 2.39))
    ax = fig.add_axes([0.085, 0.196, 0.347, 0.625])
    bx = fig.add_axes([0.604, 0.196, 0.380, 0.625])
    from nom_audit import ROOT as NOM_ROOT

    y = pd.read_csv(NOM_ROOT / "shares.csv", index_col="share").T * 1000
    assert y.shape == (3, 201)
    styles = [
        ("segment", BLUE, "o", "-", 3.6),
        ("joint", RED, "^", "--", 4.9),
        ("banzhaf", INK, "s", ":", 5.9),
    ]
    handles = {}
    for k, colour, m, ls, size in reversed(styles):
        ax.plot(y.columns, y.loc[k], lw=1.07, color=colour, ls=ls, zorder=1.8)
        line = Line2D(
            [],
            [],
            color=colour,
            ls=ls,
            lw=1.15,
            marker=m,
            ms=size,
            mfc=colour if k == "segment" else "white",
            mec=colour,
            mew=0.84,
            label=NAMES[k],
        )
        ax.plot(
            y.columns[::50],
            y.loc[k].iloc[::50],
            lw=0,
            ls="",
            marker=m,
            ms=size,
            mfc=colour if k == "segment" else "white",
            mec="white" if k == "segment" else colour,
            mew=0.25 if k == "segment" else 0.84,
            color=colour,
            label=NAMES[k],
        )
        handles[k] = line
    ax.set(
        xlim=(-0.035, 1.035),
        ylim=(3.75, 12.15),
        yticks=[4, 6, 8, 10, 12],
        xlabel=r"Cohort share $t$",
        ylabel=r"Mean locked loss ($\times 10^{-3}$)",
    )
    ax.set_xticks(y.columns[::50], ["0", "0.25", "0.5", "0.75", "1"])
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_title("(a)  Loss at a given share")
    bx.set_title("(b)  Worst loss across shares")
    bx.spines["left"].set_visible(False)
    bx.axvline(0, color=INK, lw=0.65, ls=(0, (3, 2)))
    for i, key in enumerate(["policy", "oracle", "fixed"]):
        for j, (method, colour, mark, _, _) in enumerate(styles[1:]):
            row = p.loc["pc", key, method]
            x, lo, hi = (
                row[
                    ["diff", "lo975", "hi975"] if i == 0 else ["diff", "lo95", "hi95"]
                ].to_numpy()
                * 1000
            )
            h = 2 - i + 0.146 - j * 0.292
            bx.errorbar(
                x,
                h,
                xerr=[[x - lo], [hi - x]],
                fmt=mark,
                ms=4.5 if j == 0 else 4.1,
                mew=0.9,
                color=colour,
                mfc="white",
                lw=1.02,
                capsize=2.1,
            )
    bx.hlines([0.5, 1.5], -5.25, 8.1, color=GRID, lw=0.48)
    bx.set(
        ylim=(-0.43, 2.89),
        xlim=(-5.65, 8.1),
        xticks=[-4, -2, 0, 2, 4, 6, 8],
        xlabel=r"Segment $-$ comparator ($\times 10^{-3}$)",
    )
    bx.text(
        -0.26, 2.63, "Favors Segment", ha="right", va="center", fontsize=8.1, color=BLUE
    )
    bx.text(0.32, 2.63, "Favors comparator", ha="left", va="center", fontsize=8.1)
    bx.set_yticks([2, 1, 0], ["Locked menu", "Reselection", "Fixed models"])
    bx.tick_params(axis="y", length=0, pad=3, labelsize=8.6)
    fig.legend(
        handles=[handles[k[0]] for k in styles],
        bbox_to_anchor=(0.52, 1.001),
        loc="upper center",
        ncol=3,
        frameon=False,
        handlelength=2.2,
        handletextpad=0.52,
        columnspacing=2.1,
        borderpad=0,
    )
    save(fig, "dispatch-regret")


def nomination(c):
    fig = plt.figure(figsize=(6.35, 2.24))
    ax = fig.add_axes([0.218, 0.2, 0.292, 0.64])
    bx = fig.add_axes([0.645, 0.2, 0.34, 0.64])
    x = read(ROOT / "decisions" / "breast_cancer-0.json")["regimes"]["pc"]
    val = costs({int(k): v * 1000 for k, v in x["risks"].items()})
    labels = [
        "1   Mean radius",
        "2   Worst perimeter",
        "3   Mean texture",
        "4   Texture error",
        "5   Mean smoothness",
        "6   Mean concavity",
        "7   Mean symmetry",
        "8   Concavity error",
    ]
    predecessors = figure_labels()
    ax.axhspan(-0.47, 1.49, facecolor="#edf4f8", zorder=-1)
    ax.plot([], [], "o", mfc="white", mec=INK, mew=0.85, ms=4.8, label="Initial")
    ax.plot([], [], "o", color=BLUE, ms=3.5, label="Conditional")
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.03, -0.01),
        fontsize=8,
        frameon=False,
        handlelength=1,
        handletextpad=0.25,
        borderpad=0.15,
        labelspacing=0.25,
    )
    for j, (a, b) in enumerate(zip(val["p0"], val["p1"], strict=True)):
        y = 7 - j
        ax.plot([a, b], [y, y], color=BLUE, lw=1.22)
        ax.plot(a, y, "o", mfc="white", mec=INK, ms=5.1, mew=0.88, zorder=3)
        ax.plot(b, y, "o", color=BLUE, ms=3.0, mew=0.3, zorder=4)
        label = f"h = {predecessors[j]}"
        if j in (6, 7):
            label = f"{b:.3f}   {label}"
        ax.annotate(
            label,
            (b, y),
            xytext=(4.8, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            color=RED,
            fontsize=8.1,
        )
    ax.spines["left"].set_visible(False)
    ax.set_yticks(range(8), list(reversed(labels)))
    ax.tick_params(axis="y", length=0, pad=1.2, labelsize=8.5)
    ax.set(
        xlim=(-0.58, 11.95),
        ylim=(-0.58, 7.59),
        xticks=[0, 3, 6, 9],
        xlabel=r"Validation cost ($\times 10^{-3}$)",
    )
    ax.grid(axis="x", lw=0.48, color=GRID)
    ax.set_title("(a)  Breast Cancer", x=0.19)
    data = (
        pd.read_csv(ROOT / "simulation" / "folds.csv")
        .query("design=='correlated'")
        .pivot(index="seed", columns="method", values="opportunity")
    )
    assert len(data) == 500
    row = c.loc["correlated", "opportunity", "p0"]
    np.testing.assert_allclose(
        (data.p1 - data.p0).mean(), row.delta, atol=1e-12, rtol=0
    )
    assert (data.p1 - data.p0 < -1e-12).sum() == row.wins
    for k, color, style in [
        ("p0", INK, "--"),
        ("p1", BLUE, "-"),
    ]:
        z = np.sort(data[k].to_numpy())
        assert 0.05 < z[0] and z[-1] < 0.30
        bx.step(
            np.r_[0.05, z, 0.30],
            np.r_[0, np.arange(1, len(z) + 1) / len(z), 1],
            where="post",
            lw=1.23,
            color=color,
            ls=style,
        )
    for key, share, label, pos, color, align in [
        ("p1", 0.61, "Selected by\nconditional cost", (0.055, 0.85), BLUE, "left"),
        ("p0", 0.37, "Selected by\ninitial cost", (0.29, 0.19), INK, "right"),
    ]:
        point = np.sort(data[key].to_numpy())[round(len(data) * share) - 1]
        bx.annotate(
            label,
            xy=(point, share),
            xytext=pos,
            ha=align,
            va="center",
            arrowprops=dict(arrowstyle="-", color=color, lw=0.68, shrinkB=2.1),
            fontsize=8.3,
            color=color,
            linespacing=1.0,
        )
    bx.set_title(r"(b)  Gaussian pairs, $\rho=0.95$")
    bx.set(
        xlim=(0.05, 0.30),
        ylim=(-0.015, 1.02),
        ylabel="Cumulative proportion",
        xlabel="Population cost of nomination",
    )
    bx.set_xticks(
        [0.05, 0.10, 0.15, 0.20, 0.25, 0.30], [".05", ".10", ".15", ".20", ".25", ".30"]
    )
    bx.set_yticks(np.arange(5) / 4, ["0", ".25", ".50", ".75", "1"])
    bx.grid(axis="y", color=GRID, lw=0.48)
    save(fig, "dispatch-cost")


if __name__ == "__main__":
    for path, h in read(ROOT / "evidence.json").items():
        if digest(ROOT / path) != h:
            raise ValueError(path)

    def load(path, kind):
        return pd.read_csv(ROOT / (path + ".csv")).set_index([kind, "metric", "method"])

    p, b, s, c = (
        load("panel_summary", "regime"),
        load("backup_summary", "regime"),
        load("simulation/summary", "design"),
        load("simulation/contrasts", "design"),
    )
    from nom_figures import render
    from ref_figures import render as render_reference

    render()
    render_reference()
    output(p, b, s, c)
    panels(p)
    nomination(c)
