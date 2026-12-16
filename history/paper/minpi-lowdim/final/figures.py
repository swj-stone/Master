"""Draw the four manuscript figures from the analytical formulas and results.csv."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FixedLocator
import numpy as np

import pandas as pd

HERE = Path(__file__).resolve().parent
INK = "#182d40"
TEAL = "#007467"
BLUE = "#385f9e"
GOLD = "#bd5a1d"
PURPLE = "#874885"
GRAY = "#627282"
STYLES = {
    "peer": ("Single-peer", TEAL, "-"),
    "matched": ("Marginal", PURPLE, (0, (4, 1.8))),
    "F_fixed": ("F statistic", BLUE, (0, (5, 1.5, 1.4, 1.5))),
    "random_fixed": ("Random", GOLD, (0, (1.1, 1.4))),
}
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 8.7,
        "axes.labelsize": 8.2,
        "axes.edgecolor": "#a6b2bc",
        "axes.linewidth": 0.6,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.titlecolor": INK,
        "text.color": INK,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
    }
)


def save(fig, name):
    folder = HERE / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def grid(ax):
    ax.grid(axis="y", color="#d8e0e7", lw=0.55)
    ax.tick_params(length=2.5, pad=3)


def method():
    fig, axes = plt.subplots(1, 2, figsize=(6.28, 2.30))
    fig.subplots_adjust(left=0.09, right=0.978, bottom=0.23, top=0.83, wspace=0.37)
    ax = axes[0]
    pi = np.linspace(0, 1, 401)
    for t, col in [(3, BLUE), (6, TEAL), (12, GOLD)]:
        ax.plot(pi, 1 - (1 - pi) ** t, c=col, lw=1.5, label=f"$T={t}$")
    ax.legend(loc="lower right", frameon=False, fontsize=7.5)
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1.04),
        xlabel="Normalized vote",
        ylabel="Inclusion probability",
    )
    ax.set_title("(a)  Probability of at least one draw", loc="left", fontweight="bold")
    ax = axes[1]
    r = 100
    x = np.linspace(1 / r, 1, 400)
    weights = np.column_stack([x, np.tile(((1 - x) / (r - 1))[:, None], (1, r - 1))])
    u = (1 - (1 - weights) ** 150).sum(1)
    d = 1 / (weights**2).sum(1)
    ax.plot(x, u, lw=1.7, c=TEAL, label="Expected count")
    ax.plot(x, d, lw=1.4, c=PURPLE, ls="--", label="Inverse concentration")
    ax.set(
        xlim=(0, 1),
        ylim=(0, 104),
        xlabel="Vote share of the leading feature",
        ylabel="Continuous width",
    )
    ax.vlines(0.2, 21.521739, 70.685724, color=GRAY, lw=0.85, linestyle=":")
    for value, color, text, offset in [
        (70.685724, TEAL, "70.7", (4, 3)),
        (21.521739, PURPLE, "21.5", (-24, -7)),
    ]:
        ax.scatter(
            [0.2],
            [value],
            s=18,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=5,
        )
        ax.annotate(
            text,
            (0.2, value),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.2,
            color=color,
        )
    ax.legend(loc="upper right", frameon=False, fontsize=7.2)
    ax.set_title("(b)  One large vote among 100", loc="left", fontweight="bold")
    for a in axes:
        grid(a)
    save(fig, "width")


def timing(data):
    a = data["peer"]
    full = data["full"]
    fig, axes = plt.subplots(1, 2, figsize=(6.28, 2.67))
    fig.subplots_adjust(left=0.093, right=0.979, bottom=0.19, top=0.78, wspace=0.40)
    for label, mask, color, symbol in [
        ("Classification", a.task != "regression", TEAL, "o"),
        ("Regression", a.task == "regression", GOLD, "^"),
    ]:
        for ax, y in zip(axes, [a.retained, a.total_ms / full.total_ms]):
            ax.scatter(
                a.p[mask],
                y[mask],
                s=11,
                alpha=0.57,
                c=color,
                marker=symbol,
                lw=0,
                label=label,
                clip_on=False,
            )
    for ax in axes:
        ax.set_xscale("log")
        ax.set(xlim=(3, 85000), xlabel="Input columns (log scale)")
        ax.set_xticks([10, 100, 1000, 10000], ["10", "100", "1,000", "10,000"])
        ax.axvline(32, ls=":", c=GRAY, lw=0.8, zorder=0)
        grid(ax)
    axes[0].set_title("(a)  Retained fraction", loc="left", fontweight="bold")
    axes[0].set(ylim=(-0.02, 1.04), ylabel="Selected / input columns")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_title(
        "(b)  Selection through prediction", loc="left", fontweight="bold"
    )
    axes[1].axhline(1, lw=0.95, c=INK, ls="--", zorder=0)
    axes[1].set_yscale("log")
    ratio = a.total_ms / full.total_ms
    axes[1].set(
        ylim=(min(0.02, ratio.min() * 0.8), max(1.7, ratio.max() * 1.2)),
        ylabel="Time relative to full model",
    )
    ticks = [
        v
        for v in (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4)
        if axes[1].get_ylim()[0] <= v <= axes[1].get_ylim()[1]
    ]
    axes[1].set_yticks(ticks, [f"{t:g}" for t in ticks])
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=2,
        markerscale=1.5,
        loc="upper center",
        bbox_to_anchor=(0.51, 1.02),
        frameon=False,
    )
    save(fig, "timing")


def curves(data):
    a = data["peer"]
    fig, axes = plt.subplots(2, 2, figsize=(6.28, 4.42), sharey=True)
    fig.subplots_adjust(
        left=0.104, right=0.98, top=0.807, bottom=0.126, wspace=0.14, hspace=0.49
    )
    for col, mask in enumerate([a.p <= 32, a.p > 32]):
        for row, domain in enumerate([(-0.25, 0.50), (0, 0.10)]):
            ax = axes[row, col]
            if row == 0:
                ax.axvspan(0, 0.10, color="#e1eff9", zorder=-1)
                ax.set_xticks(
                    [-0.25, 0, 0.10, 0.25, 0.50], ["−0.25", "0", "0.10", "0.25", "0.50"]
                )
                name = "≤32 columns" if col == 0 else ">32 columns"
                fig.text(
                    ax.get_position().x0,
                    0.906,
                    f"{name}  ({mask.sum()} cases)",
                    weight="bold",
                    fontsize=9.3,
                    va="top",
                )
            else:
                ax.xaxis.set_major_locator(FixedLocator(np.linspace(0, 0.10, 6)))
            ax.axvline(0.02, linestyle=(0, (2, 2)), color="#8a9ca8", lw=0.88, zorder=1)
            for key, (label, color, line) in STYLES.items():
                sub = data[key].loc[mask]
                used = sub.fast if row == 0 else sub.fast & sub.reduced
                loss = np.sort(sub.loc[used, "loss"].values)
                x = np.unique(
                    np.r_[
                        domain[0],
                        loss[(loss > domain[0]) & (loss < domain[1])],
                        domain[1],
                    ]
                )
                y = 100 * np.searchsorted(loss, x + 1.0e-12, side="right") / len(sub)
                ax.step(
                    x,
                    y,
                    where="post",
                    color=color,
                    ls=line,
                    lw=1.38 if key == "peer" else 1.18,
                    label=label,
                    zorder=4 if key == "peer" else 3,
                )
            title = "Faster than full" if row == 0 else "Fewer columns and faster"
            ax.set_title(f"({chr(97 + row * 2 + col)})  {title}", loc="left", pad=4)
            ax.set(xlim=domain, ylim=(0, 101))
            grid(ax)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=4,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.003),
        columnspacing=1.4,
        handlelength=2.6,
    )
    fig.text(
        0.53,
        0.016,
        "Allowed loss in the original test score",
        ha="center",
        fontsize=8.5,
    )
    fig.text(
        0.006,
        0.47,
        "Share of configurations (%)",
        va="center",
        rotation=90,
        fontsize=8.5,
    )
    save(fig, "curves")


def mechanisms(data):
    """Draw empirical gaps relative to Full and attainable diffuse population gaps."""
    frame = data["peer"]
    x = np.linspace(0.12, 1, 451)
    noise = 1 + 0.35**2
    fig, axes = plt.subplots(1, 2, figsize=(6.28, 2.8))
    fig.subplots_adjust(left=0.096, right=0.965, top=0.775, bottom=0.20, wspace=0.33)
    for ax, metric, title in zip(
        axes, ("R2", "BA"), ("(a)  Regression", "(b)  Classification")
    ):
        score = (
            x / noise if metric == "R2" else 1 - np.arccos(np.sqrt(x / noise)) / np.pi
        )
        ax.plot(
            x,
            score[-1] - score,
            color=BLUE,
            lw=1.35,
            label="Diffuse population gap",
            zorder=1,
        )
        ax.axhline(0.02, color=GRAY, lw=1, linestyle=(0, (2.6, 1.8)), label="0.02 loss")
        ax.axhline(0, color="#b0bdc8", lw=0.65, zorder=0)
        ax.axvspan(30 / 37, 1, color="#ecf1f5", zorder=-2)
        for name, label, color, symbol in [
            ("diffuse", "Diffuse", GOLD, "o"),
            ("proxy", "Proxy", TEAL, "^"),
        ]:
            a = frame[
                (frame.metric == metric)
                & frame.dataset.str.startswith("sim_" + name + "_")
            ]
            assert len(a) == 16 and set(a.p) == {64, 256}
            ax.scatter(
                a.retained,
                a.loss,
                marker=symbol,
                s=23,
                color=color,
                edgecolor="white",
                linewidth=0.45,
                alpha=0.88,
                label=label,
                zorder=3,
            )
        ax.set_title(title, loc="left", fontweight="bold", pad=6)
        ax.set(
            xlim=(0.12, 1.01),
            xlabel="Retained fraction",
            ylim=(-0.069, 0.82) if metric == "R2" else (-0.046, 0.32),
            ylabel=r"Loss in $R^2$" if metric == "R2" else "Loss in balanced accuracy",
        )
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        grid(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [2, 3, 0, 1]
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.01),
        frameon=False,
        handlelength=1.8,
        columnspacing=1.5,
    )
    save(fig, "mechanisms")


def frames():
    table = pd.read_csv(
        HERE / "results.csv", keep_default_na=False, float_precision="round_trip"
    )
    primary = table[table.study == "development"]
    out = {
        name: g.set_index("case_id").sort_index() for name, g in primary.groupby("arm")
    }
    assert len(out) == 6 and all(len(g) == 426 for g in out.values())
    for name in STYLES:
        assert out[name].k.equals(out["peer"].k)
    return out


if __name__ == "__main__":
    data = frames()
    method()
    timing(data)
    curves(data)
    mechanisms(data)
