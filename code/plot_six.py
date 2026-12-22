"""Readable, annotated matrix of results from the locked comparison."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import pandas as pd
from six_choices import OUT, LABELS

FONT = Path("C:/Windows/Fonts")
ORDER = [
    "minpi",
    "order0",
    "order1",
    "bound",
    "joint",
    "best6",
    "neg_width",
    "min_delta",
    "shapley",
    "banzhaf",
    "loo",
    "f_score",
    "mi",
    "ridge_coef",
    "extra_trees",
    "sfs",
    "anchor",
    "no_penalty",
    "single_quota",
    "max_drop",
    "random",
]
FIELDS = [
    ("auc", "AUC ↑", 4),
    ("accuracy", "准确率 ↑", 4),
    ("precision", "精确率 ↑", 4),
    ("recall", "召回率 ↑", 4),
    ("f1", "宏 F1 ↑", 4),
    ("r2", "平均 R² ↑", 4),
    ("realized", "固定损失 ↓", 6),
    ("diagnostic", "可达损失 ↓", 6),
    ("igd_plus", "IGD+ ↓", 6),
    ("jaccard", "Jaccard ↑", 4),
    ("support", "保留 F1 ↑", 4),
    ("exact", "全对率 ↑", 4),
]
NAVY = "#142f47"
TEXT = "#223950"
MUTED = "#47637b"
TEAL = "#00685e"


def plot():
    data = pd.read_csv(OUT / "macro.csv").set_index("method")
    syn = pd.read_csv(OUT / "synthetic_summary.csv")
    syn = syn[syn.design == "overall"].set_index("method")
    data["support"] = syn.f1
    data["exact"] = syn.exact_recovery
    assert len(set(ORDER)) == 21 and set(ORDER) == set(data.index) - {"full"}
    fig = plt.figure(figsize=(16, 10.8), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    left = 2.32
    ax.set(xlim=(0, 14.55), ylim=(28.7, 0))
    ax.axis("off")

    def rect(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, linewidth=0, color=color))

    def text(x, y, value, size=10, color=TEXT, bold=False, align="left", numbers=False):
        font = (
            FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
            if numbers
            else FontProperties(
                fname=str(FONT / ("msyhbd.ttc" if bold else "msyh.ttc"))
            )
            if (FONT / "msyh.ttc").exists()
            else FontProperties(family="sans-serif")
        )
        ax.text(
            x,
            y,
            value,
            fontproperties=font,
            fontsize=size,
            color=color,
            ha=align,
            va="center",
        )

    rect(0.24, 0.40, 0.053, 1.30, TEAL)
    text(0.43, 0.77, "八组保留六组  |  21 种特征选择方法的测试表现", 19, NAVY, True)
    text(
        0.43,
        1.57,
        "每列单独比较，箭头指示更优方向。深绿色为最优，浅绿色为其余前三名。分类精确率、召回率及 F1 均为宏平均。",
        11,
        MUTED,
    )
    groups = [
        (0, 5, "分类  /  8 个任务"),
        (5, 6, "回归  /  2 项"),
        (6, 10, "前沿损失与稳定性  /  10 个任务"),
        (10, 12, "合成信号  /  60 次"),
    ]
    rect(0.24, 2.24, left - 0.26, 0.8, NAVY)
    text(0.35, 2.64, "方法", 11, "white", True)
    for a, b, label in groups:
        rect(left + a, 2.24, b - a - 0.02, 0.8, NAVY if a != 10 else "#44536e")
        text(left + (a + b) / 2, 2.64, label, 10, "white", True, "center")
    rect(0.24, 3.04, 14.06, 0.86, "#edf2f6")
    text(0.35, 3.47, "各方法均删除两组", 9.8, MUTED)
    h = 0.89
    for j, (field, title, places) in enumerate(FIELDS):
        text(left + j + 0.49, 3.47, title, 10, NAVY, True, "center")
        series = data.loc[ORDER, field]
        rank = series.round(12).rank(method="min", ascending="↓" in title)
        for z, m in enumerate(ORDER):
            y = 3.91 + z * h
            top = rank[m] == 1
            bg = (
                TEAL
                if top
                else "#d5ede7"
                if rank[m] <= 3
                else "#f3f6f8"
                if z % 2
                else "white"
            )
            rect(left + j, y, 0.98, h - 0.016, bg)
            text(
                left + j + 0.49,
                y + h / 2,
                f"{series[m]:.{places}f}",
                10.1,
                "white" if top else TEXT,
                top or m == "bound",
                "center",
                True,
            )
    for z, m in enumerate(ORDER):
        y = 3.91 + z * h
        rect(
            0.24,
            y,
            left - 0.26,
            h - 0.016,
            "#e2ebf6" if m == "bound" else "#f3f6f8" if z % 2 else "white",
        )
        if m == "bound":
            rect(0.24, y, 0.044, h - 0.016, NAVY)
        text(0.34, y + h / 2, LABELS[m], 10.3, NAVY, m in ("minpi", "bound"))
    y = 3.91 + len(ORDER) * h
    for z in (6, 11, 16, 20, 21):
        rect(0.24, 3.91 + z * h - 0.016, 14.06, 0.021, "#adbecd")
    for j in (5, 6, 10):
        rect(left + j - 0.016, 3.04, 0.014, y - 3.04, "#bccdd6")
    text(0.34, y + 0.70, "参照  |  保留全部八组", 10, NAVY, True)
    for j, (field, _, places) in enumerate(FIELDS):
        v = data.loc["full", field]
        text(
            left + j + 0.49,
            y + 0.70,
            "—" if pd.isna(v) else f"{v:.{places}f}",
            10,
            MUTED,
            False,
            "center",
            True,
        )
    rect(0.24, y + 1.3, 14.06, 0.027, "#b9cbd7")
    text(0.30, y + 2.01, "如何读这张表", 12, NAVY, True)
    notes = [
        "固定损失与可达损失都衡量超体积变化。前者先在发现集选定前沿，再到测试集评分。后者回看全部测试候选，仅用于衡量机会损失。",
        "Jaccard 按原始特征名比较五轮选出的六组，包含初筛的波动。合成实验中有六个真实信号，全对率表示准确保留全部六个信号的比例。",
        "同一任务内先平均并列选择和五轮结果，再对任务等权平均。颜色按未展示的更高精度排序，不代表显著差异。八组参照不参与排名。",
        "原始表格与其余指标见同目录的 README.md、macro.csv 和 synthetic_summary.csv。",
    ]
    for i, s in enumerate(notes):
        text(0.30, y + 2.85 + i * 0.75, s, 10.3, MUTED)
    fig.savefig(OUT / "comparison.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
