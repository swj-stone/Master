"""Stage 4: Render publication-ready LaTeX tables and PDF/PNG figures for the 8-page manuscript.

Reads Stage 2 (`v2/outputs/stage2/`) and Stage 3 (`v2/outputs/stage3/`) summaries and outputs
to `v2/outputs/paper_assets/`:
  - Main Tables (2):
      * `tab1_upstream_main.tex`  (Table 1: 8 core rules across Linear / CART / LightGBM)
      * `tab2_nomination_main.tex` (Table 2: Real benchmark x 3 families + Unified 500-seed Sim A & B,
                                    reporting Rv, Fixed Menu, and Locked L)
  - Main Figures (3, saved as both vector `.pdf` for `paper/` and 300-DPI `.png` for `icml/`):
      * `fig1_regret_and_forest.{pdf,png}`  (Share loss curves + 3-family Rv/Fixed/L forest plot)
      * `fig2_breast_cancer_lollipop.{pdf,png}` (Side-by-side Linear vs. LightGBM conditional jump)
      * `fig3_simulations_mechanism.{pdf,png}` (Sim A rho-sweep decomposition + Sim B nonlinear CDFs)
  - Appendix Tables (4):
      * `app_tab_health_check.tex` (14-task benchmark admission, cohort sizes, CCA, and delta_u)
      * `app_tab_upstream_full11.tex` (Complete 11-rule upstream table across all 3 families)
      * `app_tab_small_sample.tex` (Small-sample sensitivity table for N < 350 tasks)
      * `app_tab_r3_and_certificates.tex` (r=3 sequential exposure/nomination + Section 5 g >= c_I table)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from menus_and_eval import ALL_UPSTREAM_RULES, CORE_UPSTREAM_RULES, RULE_LABELS
from protocol import FAMILIES

V2_DIR = Path(__file__).resolve().parent
DEFAULT_STAGE2 = V2_DIR / "outputs" / "stage2"
DEFAULT_STAGE3 = V2_DIR / "outputs" / "stage3"
DEFAULT_ASSETS = V2_DIR / "outputs" / "paper_assets"

INK, BLUE, RED, GREEN, GRID = "#202528", "#185980", "#a64827", "#2b7a4b", "#dce0e3"
FAMILY_DISPLAY = {"linear": "Linear", "cart": "CART", "lgbm": "LightGBM"}

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.8,
        "axes.labelsize": 8.8,
        "axes.titlesize": 9.5,
        "axes.titlepad": 6,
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


def _fmt(x: float) -> str:
    return f"{x * 1000.0:.3f}"


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_dir / f"{stem}.pdf",
        bbox_inches="tight",
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _write_tex(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _active_pool(df: pd.DataFrame) -> str:
    return "main" if "main" in set(df["pool"]) else "all"


def render_tables(stage2_dir: Path, stage3_dir: Path, out_dir: Path) -> None:
    hc = pd.read_csv(stage2_dir / "health_check_tasks.csv")
    up = pd.read_csv(stage2_dir / "exp1_upstream_summary.csv")
    nom2 = pd.read_csv(stage2_dir / "exp2_nomination_r2_summary.csv")
    cert = pd.read_csv(stage2_dir / "exp2_cert_g_ci_summary.csv")
    r3_nom = pd.read_csv(stage2_dir / "exp2_nomination_r3_summary.csv")
    r3_mono = pd.read_csv(stage2_dir / "exp2_r3_monotonicity_summary.csv")

    pool_main = _active_pool(up)
    hc_main = hc[hc["admitted_main"] == 1] if (hc["admitted_main"] == 1).any() else hc

    # 1. Main Table 1 (8 core rules across Linear / CART / LightGBM) & Appendix Full 11-rule Table
    for fname, rule_subset in (
        ("tab1_upstream_main.tex", CORE_UPSTREAM_RULES),
        ("app_tab_upstream_full11.tex", ALL_UPSTREAM_RULES),
    ):
        lines: list[str] = []
        for idx_f, fam in enumerate(FAMILIES):
            uN_mean = float(hc_main[f"u_full_{fam}"].mean())
            du_mean = float(hc_main[f"delta_u_{fam}"].mean())
            if idx_f > 0:
                lines.append(r"\midrule")
            lines.append(
                rf"\multicolumn{{10}}{{@{{}}l}}{{\textbf{{{FAMILY_DISPLAY[fam]}}} "
                rf"($\bar u_N = {uN_mean:.3f}$, $\overline{{\Delta u}} = {du_mean:+.3f}$)}} \\"
            )
            sub_pc = up[
                (up["pool"] == pool_main) & (up["family"] == fam) & (up["regime"] == "pc")
            ].set_index(["rule", "metric"])
            sub_rnd = up[
                (up["pool"] == pool_main)
                & (up["family"] == fam)
                & (up["regime"] == "random")
            ].set_index(["rule", "metric"])

            for r_key in rule_subset:
                r_L = sub_pc.loc[(r_key, "L")]
                r_del = sub_pc.loc[(r_key, "Delete")]
                r_cho = sub_pc.loc[(r_key, "Choose")]
                r_rv = sub_pc.loc[(r_key, "Rv")]
                r_fix = sub_pc.loc[(r_key, "Fixed")]
                r_rnd = sub_rnd.loc[(r_key, "L")]
                se_str = "---" if r_key == "segment" else _fmt(float(r_L["se"]))
                wtl_str = (
                    "---"
                    if r_key == "segment"
                    else f"{int(r_L['wins'])}/{int(r_L['ties'])}/{int(r_L['losses'])}"
                )
                row = [
                    RULE_LABELS[r_key],
                    _fmt(float(r_rv["mean"])),
                    _fmt(float(r_fix["mean"])),
                    _fmt(float(r_L["mean"])),
                    se_str,
                    wtl_str,
                    _fmt(float(r_del["mean"])),
                    _fmt(float(r_cho["mean"])),
                    _fmt(float(r_L["median"])),
                    _fmt(float(r_rnd["mean"])),
                ]
                lines.append(" & ".join(row) + r" \\")
        _write_tex(out_dir / fname, lines)

    # 2. Main Table 2 (Downstream nomination r=2 across Real x 3 families + Sim A + Sim B, with Fixed Menu!)
    t2_lines: list[str] = []
    metric_tex = {"Rv": "$R_v$", "Fixed": "Fixed", "L": "$L$"}
    nom_cols = ["initial", "restricted", "all", "mean", "center"]

    for fam in FAMILIES:
        label = f"Benchmarks ({FAMILY_DISPLAY[fam]})"
        sub = nom2[
            (nom2["pool"] == pool_main) & (nom2["family"] == fam) & (nom2["regime"] == "pc")
        ].set_index("metric")
        for idx_m, m_key in enumerate(("Rv", "Fixed", "L")):
            r = sub.loc[m_key]
            vals = [_fmt(float(r[c])) for c in nom_cols]
            t2_lines.append(
                " & ".join([label if idx_m == 0 else "", metric_tex[m_key], *vals])
                + r" \\"
            )
        t2_lines.append(r"\addlinespace[2pt]")

    simA_path = stage3_dir / "simA_summary.csv"
    if simA_path.exists():
        simA = pd.read_csv(simA_path)
        subA = simA[np.isclose(simA["rho"], 0.95)]
        if not subA.empty:
            pivA = subA.pivot(index="metric", columns="method", values="mean")
            t2_lines.append(r"\midrule")
            for idx_m, m_key in enumerate(("Rv", "Fixed", "L")):
                vals = [_fmt(float(pivA.loc[m_key, c])) for c in nom_cols]
                t2_lines.append(
                    " & ".join(
                        [
                            r"Sim.\ A (Linear, $\rho=0.95$)" if idx_m == 0 else "",
                            metric_tex[m_key],
                            *vals,
                        ]
                    )
                    + r" \\"
                )
            t2_lines.append(r"\addlinespace[2pt]")

    simB_path = stage3_dir / "simB_summary.csv"
    if simB_path.exists():
        simB = pd.read_csv(simB_path)
        for fam in FAMILIES:
            subB = simB[simB["family"] == fam]
            if subB.empty:
                continue
            pivB = subB.pivot(index="metric", columns="method", values="mean")
            label = rf"Sim.\ B ({FAMILY_DISPLAY[fam]}, $\rho=0.90$)"
            for idx_m, m_key in enumerate(("Rv", "Fixed", "L")):
                vals = [_fmt(float(pivB.loc[m_key, c])) for c in nom_cols]
                t2_lines.append(
                    " & ".join([label if idx_m == 0 else "", metric_tex[m_key], *vals])
                    + r" \\"
                )
            if fam != FAMILIES[-1]:
                t2_lines.append(r"\addlinespace[2pt]")

    _write_tex(out_dir / "tab2_nomination_main.tex", t2_lines)

    # 3. Appendix Table: 14-task Benchmark Health-Check Table
    hc_lines: list[str] = []
    for r in hc.itertuples():
        pool_str = "Main" if r.admitted_main == 1 else "Appendix"
        t_range = (
            str(r.tst_cohort_min)
            if r.tst_cohort_min == r.tst_cohort_max
            else f"{r.tst_cohort_min}--{r.tst_cohort_max}"
        )
        row = [
            r.display_name,
            r.task_type.capitalize(),
            str(r.n_total),
            str(r.p_raw),
            t_range,
            str(r.group_size_range),
            f"{r.max_inter_group_cca:.2f}",
            f"{r.u_empty_tst:.3f}",
            f"{r.u_full_linear:.3f} (${r.delta_u_linear:+.3f}$)",
            f"{r.u_full_cart:.3f} (${r.delta_u_cart:+.3f}$)",
            f"{r.u_full_lgbm:.3f} (${r.delta_u_lgbm:+.3f}$)",
            pool_str,
        ]
        hc_lines.append(" & ".join(row) + r" \\")
    _write_tex(out_dir / "app_tab_health_check.tex", hc_lines)

    # 4. Appendix Table: Small-Sample Sensitivity (if small_sample pool is non-empty)
    ss_lines: list[str] = []
    if "small_sample" in set(up["pool"]):
        for fam in FAMILIES:
            sub = up[
                (up["pool"] == "small_sample")
                & (up["family"] == fam)
                & (up["regime"] == "pc")
            ].set_index(["rule", "metric"])
            ss_lines.append(
                rf"\multicolumn{{7}}{{@{{}}l}}{{\textbf{{{FAMILY_DISPLAY[fam]}}}}} \\"
            )
            for r_key in CORE_UPSTREAM_RULES:
                row = [
                    RULE_LABELS[r_key],
                    _fmt(float(sub.loc[(r_key, "Rv")]["mean"])),
                    _fmt(float(sub.loc[(r_key, "Fixed")]["mean"])),
                    _fmt(float(sub.loc[(r_key, "L")]["mean"])),
                    _fmt(float(sub.loc[(r_key, "Delete")]["mean"])),
                    _fmt(float(sub.loc[(r_key, "Choose")]["mean"])),
                    _fmt(float(sub.loc[(r_key, "L")]["median"])),
                ]
                ss_lines.append(" & ".join(row) + r" \\")
    _write_tex(out_dir / "app_tab_small_sample.tex", ss_lines)

    # 5. Appendix Table: r=3 Multi-Step Extension & Section 5 g >= c_I Certificate Summary
    r3_lines: list[str] = []
    c_sub = cert[cert["pool"] == pool_main].set_index("family")
    m_sub = r3_mono[r3_mono["pool"] == pool_main].set_index("family")
    n3_sub = r3_nom[
        (r3_nom["pool"] == pool_main) & (r3_nom["stage"] == "k2_two_withdrawals")
    ].set_index(["family", "metric"])

    for fam in FAMILIES:
        cr = c_sub.loc[fam]
        mr = m_sub.loc[fam]
        r3_lines.append(
            rf"\multicolumn{{8}}{{@{{}}l}}{{\textbf{{{FAMILY_DISPLAY[fam]}}}: "
            rf"$g\ge c_I$ certified in {int(cr['certified_g_ge_cI_count'])}/{int(cr['n_panels'])} "
            rf"({100*cr['certified_g_ge_cI_rate']:.1f}\%); "
            rf"$r=3$ mean $(-P^{(0)},-P^{(1)},-P^{(2)})="
            rf"({_fmt(mr['mean_P0'])},{_fmt(mr['mean_P1'])},{_fmt(mr['mean_P2'])})$}} \\"
        )
        for m_key in ("Rv", "Fixed", "L"):
            nr = n3_sub.loc[(fam, m_key)]
            row = [
                f"$r=3$ ($k=2$)",
                metric_tex[m_key],
                _fmt(float(nr["initial"])),
                _fmt(float(nr["restricted"])),
                _fmt(float(nr["all"])),
                _fmt(float(nr["step1_proxy"])),
                _fmt(float(nr["mean"])),
                _fmt(float(nr["center"])),
            ]
            r3_lines.append(" & ".join(row) + r" \\")
    _write_tex(out_dir / "app_tab_r3_and_certificates.tex", r3_lines)


def render_figure1(stage2_dir: Path, out_dir: Path) -> None:
    """Figure 1: (a) Share curves for Linear & LightGBM; (b) 3-family Rv/Fixed/L forest plot."""
    shares_df = pd.read_csv(stage2_dir / "exp1_shares_201.csv")
    up_df = pd.read_csv(stage2_dir / "exp1_upstream_summary.csv")
    pool_main = _active_pool(up_df)

    fig = plt.figure(figsize=(6.5, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.35], wspace=0.28)
    ax_lin = fig.add_subplot(gs[0, 0])
    ax_lgb = fig.add_subplot(gs[0, 1], sharey=ax_lin)
    ax_for = fig.add_subplot(gs[0, 2])

    styles = [
        ("segment", "Segment", BLUE, "-", "o"),
        ("joint", "Center", RED, "--", "^"),
        ("banzhaf", "Banzhaf", INK, ":", "s"),
    ]
    for ax, fam, title in (
        (ax_lin, "linear", "(a)  Linear loss across $t$"),
        (ax_lgb, "lgbm", "(b)  LightGBM loss across $t$"),
    ):
        sub = shares_df[
            (shares_df["pool"] == pool_main) & (shares_df["family"] == fam)
        ].sort_values("share")
        t = sub["share"].to_numpy()
        for key, label, color, ls, mk in styles:
            y = sub[key].to_numpy() * 1000.0
            ax.plot(t, y, color=color, ls=ls, lw=1.1)
            ax.plot(
                t[::50],
                y[::50],
                ls="",
                marker=mk,
                ms=3.7,
                color=color,
                mfc=color if key == "segment" else "white",
                mec=color,
                mew=0.8,
                label=label,
            )
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
        ax.set_xlabel(r"Cohort share $t$")
        ax.grid(axis="y", color=GRID, lw=0.45)
        ax.set_title(title)
    ax_lin.set_ylabel(r"Mean locked loss ($\times 10^{-3}$)")

    # Forest plot: Segment minus Center / Banzhaf across Linear, CART, LightGBM under L, Fixed, Rv
    ax_for.axvline(0.0, color=INK, lw=0.65, ls=(0, (3, 2)))
    ax_for.spines["left"].set_visible(False)
    y_ticks = []
    y_labels = []
    pos = 0
    for m_idx, (m_key, m_disp) in enumerate(
        (("Rv", "$R_v$"), ("Fixed", "Fixed"), ("L", "Locked $L$"))
    ):
        for fam in reversed(FAMILIES):
            sub = up_df[
                (up_df["pool"] == pool_main)
                & (up_df["family"] == fam)
                & (up_df["regime"] == "pc")
                & (up_df["metric"] == m_key)
            ].set_index("rule")
            for c_idx, (comp, color, mk) in enumerate(
                (("joint", RED, "^"), ("banzhaf", INK, "s"))
            ):
                row = sub.loc[comp]
                lo_col, hi_col = (
                    ("lo975", "hi975") if m_key == "L" else ("lo95", "hi95")
                )
                d, lo, hi = (
                    float(row["diff"]) * 1000.0,
                    float(row[lo_col]) * 1000.0,
                    float(row[hi_col]) * 1000.0,
                )
                y_coord = pos + (0.14 if c_idx == 0 else -0.14)
                ax_for.errorbar(
                    d,
                    y_coord,
                    xerr=[[max(0.0, d - lo)], [max(0.0, hi - d)]],
                    fmt=mk,
                    ms=3.6,
                    color=color,
                    mfc="white",
                    mec=color,
                    mew=0.8,
                    lw=0.9,
                    capsize=1.8,
                )
            y_ticks.append(pos)
            y_labels.append(f"{FAMILY_DISPLAY[fam]} ({m_disp})")
            pos += 1
        if m_idx < 2:
            ax_for.axhline(pos - 0.5, color=GRID, lw=0.6)

    ax_for.set_yticks(y_ticks, y_labels)
    ax_for.tick_params(axis="y", length=0, labelsize=7.6)
    ax_for.set_xlabel(r"Segment $-$ comparator ($\times 10^{-3}$)")
    ax_for.set_title("(c)  Paired worst-loss contrasts")

    handles, labels = ax_lin.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        frameon=False,
        columnspacing=1.6,
    )
    _save_fig(fig, out_dir, "fig1_regret_and_forest")


def render_figure2(stage2_dir: Path, out_dir: Path) -> None:
    """Figure 2: Breast Cancer Fold-0 initial vs. conditional cost jump (Linear vs. LightGBM)."""
    bc_path = stage2_dir / "fig2_breast_cancer_profile.csv"
    if not bc_path.exists():
        return
    bc = pd.read_csv(bc_path)

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.45), sharey=True)
    fig.subplots_adjust(wspace=0.14)

    for ax, fam, title in (
        (axes[0], "linear", "(a)  Breast Cancer — Linear"),
        (axes[1], "lgbm", "(b)  Breast Cancer — LightGBM"),
    ):
        sub = bc[bc["family"] == fam].sort_values("group")
        if sub.empty:
            continue
        labels = [
            f"{int(r.group)}  {str(r.lead_feature).capitalize()}"
            for r in sub.itertuples()
        ]
        max_x = 0.0
        for idx, r in enumerate(sub.itertuples()):
            y_pos = 7 - idx
            x0 = float(r.initial_cost) * 1000.0
            x1 = float(r.conditional_cost) * 1000.0
            max_x = max(max_x, x1)
            ax.plot([x0, x1], [y_pos, y_pos], lw=1.2, color=BLUE)
            ax.scatter(
                x0, y_pos, edgecolor=INK, facecolor="white", s=24, lw=0.85, zorder=3
            )
            ax.scatter(
                x1, y_pos, edgecolor=BLUE, facecolor=BLUE, s=13, lw=0.6, zorder=4
            )
            ax.text(
                x1 + max(0.08, 0.03 * max(1.0, max_x)),
                y_pos,
                f"$h={r.worst_h}$",
                va="center",
                fontsize=7.6,
                color=RED if r.in_I == 0 else INK,
            )
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.45)
        ax.set_xlim(-0.04 * max(1.0, max_x), max_x * 1.28 + 0.3)
        ax.set_ylim(-0.6, 7.6)
        ax.set_xlabel(r"Validation cost ($\times 10^{-3}$)")
        ax.set_title(title)
        if ax is axes[0]:
            ax.set_yticks(range(8), list(reversed(labels)))
            ax.tick_params(axis="y", length=0, labelsize=8.1)
        else:
            ax.tick_params(axis="y", length=0)

    handles = [
        Line2D([], [], marker="o", ls="", ms=4.8, mfc="white", mec=INK, mew=0.9, label=r"Initial ($-P_i^{(0)}$)"),
        Line2D([], [], marker="o", ls="", ms=3.8, mfc=BLUE, mec=BLUE, label=r"Conditional ($-P_i^{(1)}$)"),
    ]
    fig.legend(
        handles=handles,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.54, 1.06),
        frameon=False,
        columnspacing=1.8,
    )
    _save_fig(fig, out_dir, "fig2_breast_cancer_lollipop")


def render_figure3(stage3_dir: Path, out_dir: Path) -> None:
    """Figure 3: (a) Sim A correlation sweep decomposition; (b) Sim B nonlinear model comparison."""
    simA_c = stage3_dir / "simA_contrasts.csv"
    simB_s = stage3_dir / "simB_seeds.csv"
    if not (simA_c.exists() and simB_s.exists()):
        return

    df_a = pd.read_csv(simA_c)
    df_b = pd.read_csv(simB_s)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.5, 2.42))
    fig.subplots_adjust(wspace=0.26)

    # Panel (a): Sim A rho sweep under Fixed Menu (or L)
    sub_a = df_a[df_a["metric"] == "Fixed"]
    curves = [
        ("all", "initial", "All minus Initial", BLUE, "-", "o"),
        ("restricted", "initial", "Restricted minus Initial", RED, "--", "^"),
        ("all", "restricted", "All minus Restricted", INK, ":", "s"),
    ]
    ax_a.axhline(0.0, color="#666666", lw=0.7)
    ax_a.grid(axis="y", color=GRID, lw=0.45)
    for left, right, label, color, ls, mk in curves:
        d = sub_a[(sub_a["left"] == left) & (sub_a["right"] == right)].sort_values("rho")
        x = d["rho"].to_numpy()
        ax_a.fill_between(
            x, d["low"] * 1000.0, d["high"] * 1000.0, facecolor=color, alpha=0.13, lw=0
        )
        ax_a.plot(
            x,
            d["delta"] * 1000.0,
            color=color,
            ls=ls,
            lw=1.15,
            marker=mk,
            ms=3.4,
            mfc=color if (left, right) == ("all", "initial") else "white",
            mec=color,
            mew=0.8,
            label=label,
        )
    ax_a.set_xlim(-0.02, 1.02)
    ax_a.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_xlabel(r"Within-pair correlation $\rho$")
    ax_a.set_ylabel(r"Nomination cost change ($\times 10^{-3}$)")
    ax_a.set_title(r"(a)  Sim. A linear substitutes (Fixed)")
    ax_a.legend(frameon=False, fontsize=7.6, loc="lower left")

    # Panel (b): Sim B nonlinear substitutes (paired gain All - Initial across Linear, CART, LightGBM)
    ax_b.axvline(0.0, color="#666666", lw=0.7)
    ax_b.grid(axis="y", color=GRID, lw=0.45)
    fam_styles = [
        ("linear", "Linear", INK, ":"),
        ("cart", "CART", RED, "--"),
        ("lgbm", "LightGBM", BLUE, "-"),
    ]
    sub_b = df_b[df_b["metric"] == "Fixed"]
    for fam, label, color, ls in fam_styles:
        fb = sub_b[sub_b["family"] == fam]
        if fb.empty:
            continue
        diffs = np.sort((fb["all"] - fb["initial"]).to_numpy() * 1000.0)
        cdf = np.arange(1, len(diffs) + 1) / len(diffs)
        ax_b.step(diffs, cdf, where="post", color=color, ls=ls, lw=1.25, label=label)
    ax_b.set_ylim(0.0, 1.03)
    ax_b.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_b.set_xlabel(r"All minus Initial cost ($\times 10^{-3}$)")
    ax_b.set_ylabel("Cumulative proportion")
    ax_b.set_title(r"(b)  Sim. B nonlinear ($\rho=0.90$, Fixed)")
    ax_b.legend(frameon=False, fontsize=7.8, loc="upper left")

    _save_fig(fig, out_dir, "fig3_simulations_mechanism")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage2", type=Path, default=DEFAULT_STAGE2)
    ap.add_argument("--stage3", type=Path, default=DEFAULT_STAGE3)
    ap.add_argument("--out", type=Path, default=DEFAULT_ASSETS)
    args = ap.parse_args()

    render_tables(args.stage2, args.stage3, args.out)
    render_figure1(args.stage2, args.out)
    render_figure2(args.stage2, args.out)
    render_figure3(args.stage3, args.out)
    print(f"Stage 4 rendered all LaTeX tables and PDF/PNG figures to {args.out}", flush=True)


if __name__ == "__main__":
    main()
