"""Render the reference sensitivity study using the main paper's plotting defaults."""

from cohort_figures import BLUE, GRID, RED, TASKS, save, table
from ref_audit import data, verify
import matplotlib.pyplot as plt
import numpy as np


def units(x):
    return f"${1000 * x:.3f}$" if abs(x) >= 0.0000005 else "$0$"


def results():
    means = (
        data("comparison/means")
        .query("study != 'sweep'")
        .set_index(["study", "split", "metric", "target"])
    )
    tasks = (
        data("comparison/tasks")
        .set_index(["study", "split", "metric", "target", "task"])
        .sort_index()
    )
    labels = dict(
        TASKS, anes96="ANES96", fair="Fair", randhie="RAND HIE", star98="STAR98"
    )
    panels, individual = [], []
    for study, label in [("original", "Ten"), ("extra", "Four")]:
        for split in ["pc", "random"]:
            for metric in ["L", "Rv"]:
                key = study, split, metric
                g, h = (means.loc[(*key, k)] for k in ("G", "H"))
                panels.append(
                    [
                        label,
                        "PC" if split == "pc" else "Random",
                        "$L$" if metric == "L" else "$R_v$",
                        f"{int(g.changed)}/{int(g.panels)}",
                        *[units(r.h_all - r.g_all) for r in (g, h)],
                        units(h.g_all),
                        units(h.h_all),
                        units(h.initial),
                    ]
                )
        for name in sorted(tasks.loc[(study, "pc", "L", "G"), :].index):
            g, h = (tasks.loc[(study, "pc", "L", k, name)] for k in ("G", "H"))
            individual.append(
                [
                    labels[name],
                    f"{int(g.changed)}/5",
                    units(g.g_minus_center),
                    units(g.g_all - g.g_mean),
                    units(g.h_minus_g),
                    units(h.g_all),
                    units(h.h_all),
                    units(h.h_minus_g),
                ]
            )
    table("ref-panels", panels)
    table("ref-tasks", individual)


def plot():
    d = data("comparison/contrasts").query("study == 'sweep' and metric == 'L'")
    fig, axes = plt.subplots(1, 2, figsize=(6.35, 2.27))
    fig.subplots_adjust(left=0.098, right=0.982, top=0.735, bottom=0.212, wspace=0.21)
    for j, ax in enumerate(axes):
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.axhline(0, color="#666666", lw=0.75)
        for target, label, color, ls, mark in [
            ("G", r"Pre-disruption target $G$", BLUE, "-", "o"),
            ("H", r"Shared withdrawal $H$", RED, "--", "^"),
        ]:
            left, right = (
                ("h_all", "g_all") if j else (target.lower() + "_all", "initial")
            )
            r = d[
                (d.target == target) & (d.left == left) & (d.right == right)
            ].sort_values("rho")
            x = r.rho.to_numpy()
            assert len(x) == 12 and np.all(np.diff(x) > 0)
            ax.fill_between(
                x, r.low * 1000, r.high * 1000, linewidth=0, facecolor=color, alpha=0.13
            )
            ax.plot(
                x,
                r.delta * 1000,
                ls=ls,
                marker=mark,
                markersize=3.6,
                lw=1.2,
                markeredgewidth=0.8,
                markerfacecolor="white" if target == "H" else color,
                color=color,
                label=label,
            )
        ax.set(
            xlim=(-0.016, 1.01),
            ylim=(-1.4, 5.5) if j else (-55, 4),
            xticks=[0, 0.2, 0.4, 0.6, 0.8, 1],
            yticks=range(-1, 6) if j else range(-50, 1, 10),
            xlabel=r"Within-pair correlation $\rho$",
        )
        ax.set_title(
            r"(b)  $H$-All minus $G$-All" if j else "(a)  All minus Initial", pad=3
        )
    axes[0].set_ylabel(r"Mean cost difference ($\times 10^{-3}$)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.967),
        frameon=False,
        handlelength=2,
        columnspacing=1.6,
        handletextpad=0.45,
        borderpad=0.02,
    )
    save(fig, "ref-curves")


def render():
    verify()
    results()
    plot()
