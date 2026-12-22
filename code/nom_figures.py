"""Create the nomination rows and sensitivity curves from the checked results."""

from cohort_figures import BLUE, GRID, INK, RED, save, table
from nom_audit import read, verify
import matplotlib.pyplot as plt
import numpy as np


def numbers(row, keys):
    return [f"{1000 * row[k]:.3f}" for k in keys]


def results():
    keys = ["initial", "restricted", "unrestricted", "mean", "center"]
    labels = {"L": "$L$", "Rv": "$R_v$"}
    headline = []
    archive = read("archive/ablation").set_index(["design", "metric"])
    tasks = read("tasks/summary").set_index(["regime", "metric"])
    sweep = read("sweep/summary")
    matched = sweep[sweep.rho == 0.95].pivot(
        index="metric", columns="method", values="mean"
    )
    sources = [
        ("Original simulation", archive.loc["correlated"]),
        (
            "New simulation",
            matched.rename(
                columns={"p0": "initial", "p0_p1": "restricted", "p1": "unrestricted"}
            ),
        ),
        ("Original 10 tasks", archive.loc["pc"]),
        ("Additional 4 tasks", tasks.loc["pc"]),
    ]
    for label, spec in sources:
        for m in ["Rv", "L"]:
            headline.append(
                [label if m == "Rv" else "", labels[m], *numbers(spec.loc[m], keys)]
            )
    table("nom-main", headline)

    task_data = read("tasks/tasks")
    names = {
        "anes96": "ANES96",
        "fair": "Fair",
        "randhie": "RAND HIE",
        "star98": "STAR98",
    }
    tab = []
    for r in task_data[task_data.metric == "L"].to_dict("records"):
        tab.append(
            [
                names[r["task"]],
                "PC" if r["regime"] == "pc" else "Random",
                *numbers(
                    r,
                    [
                        "initial",
                        "banzhaf_tie",
                        "restricted",
                        "unrestricted",
                        "mean",
                        "center",
                        "uniform",
                    ],
                ),
                f"${1000 * r['unrestricted_minus_restricted']:.3f}$",
            ]
        )
    table("nom-tasks", tab)

    contrasts = read("sweep/contrasts").set_index(["metric", "left", "right", "rho"])
    out = []
    for r in read("sweep/outside").itertuples():
        row = [f"{r.rho:g}", r.any_outside]
        for m in ("L", "Rv"):
            for method in ("p0", "mean"):
                a = contrasts.loc[m, "p1", method, r.rho]
                row.extend(
                    [
                        f"${1000 * a.delta:.2f}$",
                        f"$[{1000 * a.low:.2f},{1000 * a.high:.2f}]$",
                    ]
                )
        out.append(row)
    table("nom-sweep", out)


def plot():
    fig, axes = plt.subplots(1, 2, figsize=(6.35, 2.06), sharey=True)
    fig.subplots_adjust(left=0.098, right=0.982, top=0.714, bottom=0.222, wspace=0.114)
    data = read("sweep/contrasts")
    keys = [
        ("p1", "p0", "All minus Initial", BLUE, "-", "o"),
        ("p0_p1", "p0", "Restricted minus Initial", RED, "--", "^"),
        ("p1", "p0_p1", "All minus Restricted", INK, ":", "s"),
    ]
    for ax, metric, title in zip(
        axes,
        ("L", "Rv"),
        (r"(a)  Locked menus, $L$", r"(b)  Reselection, $R_v$"),
        strict=True,
    ):
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.axhline(0, color="#666666", lw=0.75)
        for left, right, label, color, ls, marker in keys:
            d = data[
                (data.metric == metric) & (data.left == left) & (data.right == right)
            ].sort_values("rho")
            x = d.rho.to_numpy()
            assert len(x) == 12 and np.all(np.diff(x) > 0)
            ax.fill_between(
                x, d.low * 1000, d.high * 1000, linewidth=0, facecolor=color, alpha=0.13
            )
            ax.plot(
                x,
                d.delta * 1000,
                ls=ls,
                marker=marker,
                markersize=3.6,
                lw=1.2,
                markeredgewidth=0.8,
                markerfacecolor="white" if left != "p1" or right != "p0" else color,
                color=color,
                label=label,
            )
        ax.set(
            xlim=(-0.016, 1.01),
            ylim=(-55, 4),
            xticks=[0, 0.2, 0.4, 0.6, 0.8, 1],
            yticks=[-50, -40, -30, -20, -10, 0],
            xlabel=r"Within-pair correlation $\rho$",
        )
        ax.set_title(title, pad=3)
    axes[0].set_ylabel(r"Mean cost difference ($\times 10^{-3}$)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.946),
        frameon=False,
        handlelength=2,
        columnspacing=1.3,
        handletextpad=0.45,
        borderpad=0.02,
    )
    save(fig, "nom-curves")


def render():
    verify()
    results()
    plot()
