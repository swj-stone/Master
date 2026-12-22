"""Plot paired test gains from the fixed two-deletion study."""

from plot_comparison import LABELS, PAPER, ROOT, plt, pd


def main():
    output = ROOT / "analysis" / "index"
    by = pd.read_csv(output / "by_task.csv").pivot(
        index="dataset", columns="method", values="realized"
    )
    gains = 1000 * by[["minpi", "order0"]].sub(by["bound"], axis=0)
    gains = gains.sort_values("minpi", ascending=False)
    plt.rcParams.update(
        {
            "font.size": 8,
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "text.color": "#1b2e3e",
            "xtick.color": "#314957",
            "ytick.color": "#314957",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(5.58, 2.65), sharey=True)
    fig.subplots_adjust(left=0.185, right=0.985, top=0.88, bottom=0.13, wspace=0.22)
    for ax, col, title, ticks, limits in zip(
        axes,
        ("minpi", "order0"),
        ("(a)  Gain over original MinPI", "(b)  Gain over order zero"),
        ([0, 5, 10, 15, 20], [0, 0.3, 0.6, 0.9, 1.2]),
        ((-1.9, 26.4), (-0.1, 1.61)),
        strict=True,
    ):
        ax.set_title(title, fontsize=8.6, loc="left", pad=7)
        ax.set_xlim(*limits)
        ax.set_xticks(ticks)
        ax.grid(axis="x", lw=0.5, color="#d6dfe1")
        ax.set_axisbelow(True)
        ax.axvline(0, color="#657c8c", lw=0.7)
        ax.set_ylim(len(gains) - 0.5, -0.5)
        ax.set_yticks(range(len(gains)), [LABELS[d] for d in gains.index])
        ax.tick_params(length=0, pad=3)
        for y, value in enumerate(gains[col]):
            if abs(value) < 1e-9:
                ax.plot(0, y, "o", ms=3.5, color="white", mec="#526774", mew=0.8)
                continue
            color = "#006b71" if value > 0 else "#ac4315"
            ax.barh(y, value, height=0.43, color=color)
            ax.annotate(
                f"{value:+.2f}" if col == "minpi" else f"{value:+.3f}",
                xy=(max(0, value), y),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                color=color,
                fontsize=7.4,
            )
    fig.savefig(PAPER / "index-gains.pdf", metadata={"CreationDate": None})
    fig.savefig(output / "index-gains.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
