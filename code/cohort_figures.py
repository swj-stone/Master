"""Publication figures and table rows, rendered solely from locked evidence."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from cohort_study import ROOT as D, read, digest

P = Path(__file__).resolve().parents[1] / "paper"
INK, BLUE, RED, GRID = "#202528", "#185980", "#a64827", "#dce0e3"
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.8,
        "axes.titlepad": 7,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "axes.linewidth": 0.55,
        "pdf.fonttype": 42,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "axes.axisbelow": True,
    }
)
LABELS = dict(
    minpi="Threshold MinPI",
    min_delta="Min. marginal",
    shapley="Shapley",
    banzhaf="Banzhaf",
    joint="Center",
    two_views="Endpoints",
    coupled="Box",
    segment="Segment",
)
TASKS = dict(
    abalone="Abalone",
    breast_cancer="Breast Cancer",
    credit_card_fraud="Fraud",
    diabetes="Diabetes",
    digits="Digits",
    gisette="Gisette",
    isolet="ISOLET",
    madelon="Madelon",
    spambase="Spambase",
    wine="Wine",
)


def save(fig, name):
    fig.savefig(P / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(P / (name + ".png"), dpi=230)
    plt.close(fig)


def table(name, rows):
    (P / (name + ".tex")).write_bytes(
        ("".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows)).encode()
    )


def figure1(summary):
    fig = plt.figure(figsize=(6.35, 2.44))
    ax = fig.add_axes([0.078, 0.195, 0.35, 0.635])
    bx = fig.add_axes([0.615, 0.195, 0.37, 0.635])
    ax.set_title("(a)  Disjoint cohorts")
    handles = []
    for k, color, mark, ls in [
        ("joint", RED, "s", "--"),
        ("banzhaf", INK, "^", ":"),
        ("segment", BLUE, "o", "-"),
    ]:
        y = (
            summary.loc[("hard", k), [f"t{t}" for t in (0, 25, 50, 75, 100)]].values
            * 1000
        )
        (line,) = ax.plot(
            np.arange(5) / 4,
            y,
            ls,
            color=color,
            lw=1.15,
            marker=mark,
            ms=4,
            mec=color,
            mfc=color if k == "segment" else "white",
            mew=0.9,
            label=LABELS[k],
        )
        handles.append(line)
    ax.set(
        ylim=(1.25, 7.15),
        xlim=(-0.045, 1.045),
        yticks=[2, 3, 4, 5, 6, 7],
        xlabel=r"Test weight $t$",
        ylabel=r"Mean regret ($\times 10^{-3}$)",
    )
    ax.set_xticks(np.arange(5) / 4, ["0", ".25", ".5", ".75", "1"])
    ax.grid(axis="y", color=GRID, lw=0.45)
    bx.set_title("(b)  Worst regret across mixtures")
    bx.spines["left"].set_visible(False)
    bx.axvline(0, color=INK, lw=0.7, ls=(0, (3, 2)))
    for y, regime in enumerate(["iid", "soft", "hard"]):
        for i, (k, color, mark) in enumerate(
            [("joint", RED, "s"), ("banzhaf", INK, "^")]
        ):
            row = summary.loc[regime, k]
            x, lo, hi = row[["diff", "lo", "hi"]].values * 1000
            bx.errorbar(
                x,
                y + 0.14 - i * 0.28,
                xerr=[[x - lo], [hi - x]],
                fmt=mark,
                ms=4.3,
                mew=0.9,
                color=color,
                mfc="white",
                lw=1,
                capsize=2.3,
            )
    bx.hlines([0.5, 1.5], -7.25, 4.5, color=GRID, lw=0.55)
    bx.set(
        ylim=(-0.42, 2.42),
        xlim=(-7.25, 4.5),
        xticks=[-6, -4, -2, 0, 2, 4],
        xlabel=r"Segment $-$ comparator ($\times 10^{-3}$)",
    )
    bx.set_yticks([0, 1, 2], ["Random", "Weighted", "Disjoint"])
    bx.tick_params(axis="y", length=0, pad=2)
    fig.legend(
        handles=[handles[i] for i in [2, 0, 1]],
        bbox_to_anchor=(0.53, 1.002),
        loc="upper center",
        ncol=3,
        frameon=False,
        handlelength=1.9,
        handletextpad=0.55,
        columnspacing=1.8,
        borderpad=0,
    )
    save(fig, "cohort-regret")


def figure2():
    fig = plt.figure(figsize=(6.35, 2.48))
    left = fig.add_axes([0.242, 0.18, 0.274, 0.625])
    right = fig.add_axes([0.644, 0.18, 0.342, 0.625])
    data = (
        pd.read_csv(D / "profiles.csv")
        .query("dataset=='breast_cancer' and regime=='hard' and fold==0")
        .sort_values("group")
    )
    assert data.group.tolist() == list(range(1, 9))
    left.set_title("(a)  Breast Cancer", x=0.20)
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
    for i, row in enumerate(data.itertuples()):
        x, y = row.first * 1000, row.second * 1000
        left.plot([x, y], [7 - i, 7 - i], lw=1.15, color=BLUE)
        left.scatter(
            x, 7 - i, edgecolor=INK, facecolor="white", s=24, lw=0.85, zorder=3
        )
        left.scatter(y, 7 - i, edgecolor=BLUE, facecolor=BLUE, s=7.8, lw=0.5, zorder=4)
    left.spines["left"].set_visible(False)
    left.set_yticks(range(8), list(reversed(labels)))
    left.tick_params(axis="y", length=0, pad=1.2, labelsize=8.5)
    left.set(
        xlim=(-0.18, 3.06),
        ylim=(-0.55, 7.6),
        xticks=[0, 1, 2, 3],
        xlabel=r"Conditional cost ($\times 10^{-3}$)",
    )
    left.grid(axis="x", lw=0.45, color=GRID)
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            ms=4.8,
            mfc="white",
            mec=INK,
            mew=0.9,
            label=r"$-P_i^{(0)}$",
        ),
        Line2D([], [], marker="o", ls="", ms=3.2, color=BLUE, label=r"$-P_i^{(1)}$"),
    ]
    fig.legend(
        handles=handles,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.262, 1.000),
        frameon=False,
        handletextpad=0.2,
        borderpad=0,
        columnspacing=1.3,
        fontsize=9,
    )
    dr = pd.read_csv(D / "mechanism" / "profile_draws.csv").query("r==2")
    curves = []
    for design, color, ls, label in [
        ("independent", INK, "--", "0"),
        ("substitutes", BLUE, "-", "0.95"),
    ]:
        v = dr.loc[dr.design == design, "delta"].to_numpy()
        assert len(v) == 200
        x = np.r_[0, np.sort(v), 0.21]
        y = np.r_[0, np.arange(1, 201) / 200, 1]
        (line,) = right.step(
            x, y, where="post", lw=1.15, ls=ls, color=color, label=rf"$\rho={label}$"
        )
        curves.append(line)
    right.set_title("(b)  Gaussian pairs")
    right.set(
        xlabel=r"Mean cost increase per replicate",
        xlim=(0, 0.21),
        ylim=(0, 1.035),
        yticks=np.arange(5) / 4,
        ylabel="Cumulative proportion",
    )
    right.set_xticks(np.arange(5) * 0.05, ["0", ".05", ".10", ".15", ".20"])
    right.grid(axis="y", lw=0.45, color=GRID)
    fig.legend(
        handles=curves,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.804, 1.000),
        frameon=False,
        handletextpad=0.45,
        borderpad=0,
        columnspacing=1.3,
        fontsize=9,
    )
    save(fig, "conditional-cost")


def rows(s):
    main, allreg, mixes = [], [], []
    for k, label in LABELS.items():
        h = s.loc["hard", k]
        soft = s.loc["soft", k]
        iid = s.loc["iid", k]

        def fmt(f):
            return f"{1000 * f:.3f}"

        main.append(
            [
                label,
                fmt(h["mean"]),
                fmt(h["median"]),
                fmt(h.paired_se) if k != "segment" else "---",
                f"{int(h.wins)}/{int(h.ties)}/{int(h.losses)}"
                if k != "segment"
                else "---",
                fmt(soft["mean"]),
                fmt(iid["mean"]),
                f"{iid.hv:.5f}",
            ]
        )
        allreg.append(
            [label]
            + [
                entry
                for x in [h, soft, iid]
                for entry in [fmt(x["mean"]), fmt(x["median"]), f"{x.hv:.5f}"]
            ]
        )
        mixes.append(
            [label] + [fmt(h[f"t{t}"]) for t in (0, 25, 50, 75, 100)] + [fmt(h["mean"])]
        )
    table("cohort-main", main)
    table("cohort-regimes", allreg)
    table("cohort-mixes", mixes)
    d = (
        pd.read_csv(D / "tasks.csv")
        .query("regime=='hard'")
        .set_index(["dataset", "method"])
    )
    table(
        "cohort-tasks",
        [
            [name] + [f"{d.loc[(task, k), 'worst'] * 1000:.3f}" for k in LABELS]
            for task, name in TASKS.items()
        ],
    )
    t = pd.read_csv(D / "timing.csv")

    def span(x):
        return str(x.min()) if x.min() == x.max() else f"{x.min()}--{x.max()}"

    dataset = []
    for key, name in TASKS.items():
        x = t[t.dataset == key]
        meta = read(D / "meta" / (key + "-0.json"))
        sizes = sum(meta["counts"].values())
        dataset.append(
            [
                name,
                sizes,
                x.raw.iloc[0],
                span(x.varying),
                span(pd.concat([x.min_group, x.max_group])),
                span(x.n_low),
                span(x.n_high),
                f"{x.table_ms.median():.1f}",
            ]
        )
    table("cohort-datasets", dataset)
    m = pd.read_csv(D / "mechanism" / "policy_summary.csv").set_index(
        ["design", "r", "method"]
    )
    p = pd.read_csv(D / "mechanism" / "profile_summary.csv").set_index(["design", "r"])
    simulation, mechanism = [], []
    for name, rho in (("independent", "0"), ("substitutes", "0.95")):
        for r in [2, 3]:
            u, j, z = [
                m.loc[name, r, method]
                for method in ["singleton", "joint", "joint_minus_singleton"]
            ]
            simulation.append(
                [
                    rho,
                    r,
                    f"{100 * u.erase_pair:.1f}",
                    f"{100 * j.erase_pair:.1f}",
                    fmt(u.population_regret),
                    fmt(j.population_regret),
                    "0.000"
                    if z.population_regret == 0
                    else "$" + f"{1000 * z.population_regret:+.3f}" + "$",
                    fmt(z.population_regret_se),
                ]
            )
            row = p.loc[name, r]
            mechanism.append(
                [
                    rho,
                    r,
                    fmt(-row.P0),
                    fmt(-row.P1),
                    fmt(-row.P2) if r == 3 else "---",
                    fmt(row.delta),
                    fmt(row.delta_se),
                    fmt(row.mate_cost),
                    fmt(row.control_cost),
                ]
            )
    table("cohort-ranks", simulation)
    table("cohort-mechanism", mechanism)
    cert = pd.read_csv(D / "certificates.csv")
    summary = []
    for g, label in zip(
        ["hard", "soft", "iid", "simulation"],
        ["Disjoint", "Weighted", "Random", "Gaussian"],
    ):
        x = cert.loc[cert.regime == g]
        summary.append(
            [
                label,
                len(x),
                int((x.interior > 0).sum()),
                int(x.changed.sum()),
                int(x.certified.sum()),
                fmt(x.certificate.mean()),
                fmt(x.excess.mean()),
                fmt(x.excess.max()),
            ]
        )
    table("cohort-certs", summary)


if __name__ == "__main__":
    for key, h in read(D / "evidence.json").items():
        if digest(D / key) != h:
            raise ValueError(key)
    summary = pd.read_csv(D / "summary.csv").set_index(["regime", "method"])
    rows(summary)
    figure1(summary)
    figure2()
