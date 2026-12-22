"""Generate all 11-task LaTeX table fragments and Gnuplot-styled Figures 1-3 for result/paper_assets."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from experiment.paths import EVALUATION_DIR, PAPER_ASSETS_DIR, SIMULATIONS_DIR, SUPPLEMENTARY_DIR


BOOTSTRAP_SEED = 819228
BOOTSTRAP_DRAWS = 50_000
EPS = 1e-12

# Exact Gnuplot 5.0 / 6.0 default palette (from share/gnuplot/6.0/colors_default.gp)
GP_LT1 = "#9400d3"  # dark-violet
GP_LT2 = "#009e73"  # green
GP_LT3 = "#56b4e9"  # sky-blue
GP_LT4 = "#e69f00"  # orange
GP_LT6 = "#0072b2"  # dark-blue
GP_LT7 = "#e51e10"  # red
GP_BLACK = "#000000"
GP_GRAY = "#7f7f7f"


def fmt_num(x: float) -> str:
    val = round(float(x), 2)
    if abs(val) < 0.005:
        val = 0.0
    if val < 0:
        return f"$-${abs(val):.2f}"
    return f"{val:.2f}"


def fmt_ci(lo: float, hi: float) -> str:
    return f"[{fmt_num(lo)}, {fmt_num(hi)}]"


def simulation_table(linear: pd.DataFrame, nonlinear: pd.DataFrame) -> str:
    """Render Table A8, determining minima before rounding to paper units."""
    methods = ["initial", "restricted", "all", "mean", "center"]
    rows = []
    for title, frame, family, rho in (
        ("A, 0", linear, "linear", 0.0),
        ("A, .95", linear, "linear", 0.95),
        ("B, Linear", nonlinear, "linear", 0.9),
        ("B, CART", nonlinear, "cart", 0.9),
        ("B, LightGBM", nonlinear, "lgbm", 0.9),
    ):
        if rows:
            rows.append(r"\addlinespace[2pt]")
        sample = frame[(frame["family"] == family) & np.isclose(frame["rho"], rho)]
        means = sample.pivot(index="metric", columns="method", values="mean")
        for metric, label in (("L", "$L$"), ("Fixed", "Fixed"), ("Rv", "$R_v$")):
            costs = means.loc[metric, methods] * 1000
            if not np.isfinite(costs).all():
                raise ValueError(f"Missing simulation cost for {title}, {metric}")
            cells = [title if metric == "L" else "", label]
            best = costs.min()
            for value in costs:
                text = f"{value:.2f}"
                cells.append(r"\textbf{" + text + "}" if value == best else text)
            rows.append(" & ".join(cells) + r" \\")
    return "\n".join(rows) + "\n"


def apply_gnuplot_rc() -> None:
    """Configure Matplotlib to match classic Gnuplot pdfcairo border, inward ticks, and serif type."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.6,
            "axes.labelsize": 8.6,
            "axes.titlesize": 9.0,
            "axes.edgecolor": GP_BLACK,
            "axes.linewidth": 0.68,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.spines.left": True,
            "axes.spines.bottom": True,
            "xtick.color": GP_BLACK,
            "ytick.color": GP_BLACK,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "xtick.major.width": 0.62,
            "ytick.major.width": 0.62,
            "text.color": GP_BLACK,
            "axes.labelcolor": GP_BLACK,
            "pdf.fonttype": 42,
        }
    )


def style_gnuplot_ax(ax: plt.Axes, grid_axis: str = "both") -> None:
    if grid_axis in ("x", "both"):
        ax.xaxis.grid(True, color="#9a9a9a", linestyle=(0, (1.2, 2.2)), linewidth=0.48, zorder=0)
    if grid_axis in ("y", "both"):
        ax.yaxis.grid(True, color="#9a9a9a", linestyle=(0, (1.2, 2.2)), linewidth=0.48, zorder=0)
    ax.set_axisbelow(True)


def add_gnuplot_key(
    ax: plt.Axes,
    handles: list[Line2D],
    loc: str = "upper right",
    fontsize: float = 7.9,
    bbox_to_anchor: tuple[float, float] | None = None,
) -> None:
    """Gnuplot default key: inside plot, vertical, text right-aligned on left & sample on right."""
    kwargs = dict(
        handles=handles,
        loc=loc,
        markerfirst=False,
        frameon=True,
        facecolor="white",
        framealpha=0.88,
        edgecolor="none",
        fontsize=fontsize,
        handlelength=1.9,
        handletextpad=0.55,
        labelspacing=0.32,
        borderpad=0.28,
    )
    if bbox_to_anchor is not None:
        kwargs["bbox_to_anchor"] = bbox_to_anchor
    leg = ax.legend(**kwargs)
    for txt in leg.get_texts():
        txt.set_ha("right")


def main() -> None:
    PAPER_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    hc = pd.read_csv(EVALUATION_DIR / "health_check_tasks.csv")
    m11 = hc[hc["admitted_main"] == 1].copy()
    main_ids = sorted(m11["task_id"].tolist())
    assert len(main_ids) == 11

    # 1. tasks.tex (11 benchmark tasks)
    type_map = {"regression": "R", "binary": "B", "multiclass": "M"}
    task_lines = []
    for _, r in m11.iterrows():
        rows_fmt = f"{int(r['n_total']):,}"
        p_fmt = f"{int(r['p_raw']):,}"
        t_code = type_map[r["task_type"]]
        rng_str = str(r["group_size_range"])
        u0 = r["u_empty_tst"] * 1000
        ul = r["u_full_linear"] * 1000
        uc = r["u_full_cart"] * 1000
        ug = r["u_full_lgbm"] * 1000
        task_lines.append(
            f"{r['display_name']} & {t_code} & {rows_fmt} & {p_fmt} & {rng_str} & {u0:.1f} & {ul:.1f} & {uc:.1f} & {ug:.1f} \\\\"
        )
    (PAPER_ASSETS_DIR / "tasks.tex").write_text("\n".join(task_lines) + "\n", encoding="utf-8")

    # 2. Upstream tables
    u_sum = pd.read_csv(EVALUATION_DIR / "exp1_upstream_summary.csv")
    u_main = u_sum[u_sum["pool"] == "main"].copy()

    core8_order = [
        "segment",
        "two_views",
        "joint",
        "coupled",
        "banzhaf",
        "robust_banzhaf",
        "shapley",
        "minpi",
    ]
    all11_order = core8_order + ["min_delta", "single", "uniform"]
    fams = ["linear", "cart", "lgbm"]
    fam_titles = {"linear": "Linear", "cart": "CART", "lgbm": "LightGBM"}

    def get_u(fam: str, reg: str, metric: str, rule: str) -> pd.Series:
        sub = u_main[
            (u_main["family"] == fam)
            & (u_main["regime"] == reg)
            & (u_main["metric"] == metric)
            & (u_main["rule"] == rule)
        ]
        return sub.iloc[0]

    best_T1 = {}
    for fam in fams:
        for met in ("L", "Delete"):
            vals = {rk: float(get_u(fam, "pc", met, rk)["mean"]) * 1000 for rk in core8_order}
            min_v = min(vals.values())
            best_rk = min(vals, key=vals.get)
            best_T1[(fam, met)] = {rk for rk, v in vals.items() if abs(v - min_v) < 1e-9} | {best_rk}

    t1_lines = []
    for rk in core8_order:
        lbl = get_u("linear", "pc", "L", rk)["rule_label"]
        cells = [lbl]
        for fam in fams:
            for met in ("L", "Delete"):
                v = float(get_u(fam, "pc", met, rk)["mean"]) * 1000
                s = f"{v:.2f}"
                if rk in best_T1[(fam, met)]:
                    s = f"\\textbf{{{s}}}"
                cells.append(s)
        t1_lines.append(" & ".join(cells) + " \\\\")
    (PAPER_ASSETS_DIR / "rows-joint.tex").write_text("\n".join(t1_lines) + "\n", encoding="utf-8")

    dj_lines = []
    for fam in fams:
        dj_lines.append("\\midrule")
        dj_lines.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{fam_titles[fam]}}}}} \\\\")
        for rk in all11_order:
            rL = get_u(fam, "pc", "L", rk)
            rF = get_u(fam, "pc", "Fixed", rk)
            rR = get_u(fam, "pc", "Rv", rk)
            rRnd = get_u(fam, "random", "L", rk)
            lbl = rL["rule_label"]
            mean_s = f"{rL['mean']*1000:.2f}"
            med_s = f"{rL['median']*1000:.2f}"
            fix_s = f"{rF['mean']*1000:.2f}"
            rv_s = f"{rR['mean']*1000:.2f}"
            rnd_s = f"{rRnd['mean']*1000:.2f}"
            if rk == "segment":
                wtl_s = "---"
                ci_s = "---"
            else:
                wtl_s = f"{int(rL['wins'])}/{int(rL['ties'])}/{int(rL['losses'])}"
                ci_s = fmt_ci(rL["lo95"] * 1000, rL["hi95"] * 1000)
            dj_lines.append(
                f"{lbl} & {mean_s} & {med_s} & {wtl_s} & {fix_s} & {rv_s} & {rnd_s} & {ci_s} \\\\"
            )
    (PAPER_ASSETS_DIR / "detail-joint.tex").write_text("\n".join(dj_lines) + "\n", encoding="utf-8")

    parts_lines = []
    for rk in all11_order:
        lbl = get_u("linear", "pc", "L", rk)["rule_label"]
        cells = [lbl]
        for fam in fams:
            d_v = float(get_u(fam, "pc", "Delete", rk)["mean"]) * 1000
            c_v = float(get_u(fam, "pc", "Choose", rk)["mean"]) * 1000
            cells.extend([f"{d_v:.2f}", f"{c_v:.2f}"])
        parts_lines.append(" & ".join(cells) + " \\\\")
    (PAPER_ASSETS_DIR / "parts.tex").write_text("\n".join(parts_lines) + "\n", encoding="utf-8")

    # 3. Nomination tables
    n_tasks_df = pd.read_csv(EVALUATION_DIR / "exp2_nomination_r2_tasks.csv")
    n_sum_df = pd.read_csv(EVALUATION_DIR / "exp2_nomination_r2_summary.csv")

    core5_nom = ["initial", "restricted", "all", "mean", "center"]
    all9_nom = [
        "initial",
        "restricted",
        "all",
        "mean",
        "center",
        "banzhaf_tie",
        "banzhaf",
        "single",
        "uniform",
    ]
    nom_labels = {
        "initial": "Initial",
        "restricted": "Restricted",
        "all": "All",
        "mean": "Mean",
        "center": "Center",
        "banzhaf_tie": "Banzhaf in $I$",
        "banzhaf": "Banzhaf",
        "single": "Singleton",
        "uniform": "Uniform",
    }

    def get_n_sum(fam: str, reg: str, metric: str) -> pd.Series:
        return n_sum_df[
            (n_sum_df["pool"] == "main")
            & (n_sum_df["family"] == fam)
            & (n_sum_df["regime"] == reg)
            & (n_sum_df["metric"] == metric)
        ].iloc[0]

    best_T2 = {}
    for fam in fams:
        for met in ("Rv", "L"):
            rrow = get_n_sum(fam, "pc", met)
            vals = {mk: float(rrow[mk]) * 1000 for mk in core5_nom}
            min_v = min(vals.values())
            best_mk = min(vals, key=vals.get)
            best_T2[(fam, met)] = {mk for mk, v in vals.items() if abs(v - min_v) < 1e-9} | {best_mk}

    t2_lines = []
    for mk in core5_nom:
        cells = [nom_labels[mk]]
        for fam in fams:
            for met in ("Rv", "L"):
                v = float(get_n_sum(fam, "pc", met)[mk]) * 1000
                s = f"{v:.2f}"
                if mk in best_T2[(fam, met)]:
                    s = f"\\textbf{{{s}}}"
                cells.append(s)
        t2_lines.append(" & ".join(cells) + " \\\\")
    (PAPER_ASSETS_DIR / "rows-nomination.tex").write_text("\n".join(t2_lines) + "\n", encoding="utf-8")

    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(main_ids), size=(BOOTSTRAP_DRAWS, len(main_ids))
    )
    dn_lines = []
    fig1b_data: dict[str, dict[str, tuple[float, float, float]]] = {fam: {} for fam in fams}
    for fam in fams:
        dn_lines.append("\\midrule")
        dn_lines.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{fam_titles[fam]}}}}} \\\\")
        sub_pc_L = n_tasks_df[
            (n_tasks_df["family"] == fam)
            & (n_tasks_df["regime"] == "pc")
            & (n_tasks_df["metric"] == "L")
            & (n_tasks_df["task_id"].isin(main_ids))
        ].sort_values("task_id")
        assert list(sub_pc_L["task_id"]) == main_ids
        vec_all = sub_pc_L["all"].to_numpy(dtype=float)
        rL = get_n_sum(fam, "pc", "L")
        rF = get_n_sum(fam, "pc", "Fixed")
        rR = get_n_sum(fam, "pc", "Rv")
        rRnd = get_n_sum(fam, "random", "L")
        for mk in all9_nom:
            vec_m = sub_pc_L[mk].to_numpy(dtype=float)
            mean_s = f"{float(rL[mk])*1000:.2f}"
            med_s = f"{float(np.median(vec_m))*1000:.2f}"
            fix_s = f"{float(rF[mk])*1000:.2f}"
            rv_s = f"{float(rR[mk])*1000:.2f}"
            rnd_s = f"{float(rRnd[mk])*1000:.2f}"
            if mk == "all":
                wtl_s = "---"
                ci_s = "---"
            else:
                diff_vec = vec_all - vec_m
                boot = diff_vec[draws].mean(axis=1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                w = int(np.sum(diff_vec < -EPS))
                t = int(np.sum(np.abs(diff_vec) <= EPS))
                l = int(np.sum(diff_vec > EPS))
                wtl_s = f"{w}/{t}/{l}"
                ci_s = fmt_ci(lo * 1000, hi * 1000)
                if mk in ("initial", "restricted", "mean", "center"):
                    fig1b_data[fam][mk] = (
                        float(np.mean(diff_vec)) * 1000,
                        float(lo) * 1000,
                        float(hi) * 1000,
                    )
            dn_lines.append(
                f"{nom_labels[mk]} & {mean_s} & {med_s} & {wtl_s} & {fix_s} & {rv_s} & {rnd_s} & {ci_s} \\\\"
            )
    (PAPER_ASSETS_DIR / "detail-nomination.tex").write_text("\n".join(dn_lines) + "\n", encoding="utf-8")

    # 4. quotas.tex
    if (SUPPLEMENTARY_DIR / "quota_panels.csv").exists():
        qp = pd.read_csv(SUPPLEMENTARY_DIR / "quota_panels.csv")
        qp11 = qp[qp["task_id"].isin(main_ids) & (qp["regime"] == "pc")]
        q_lines = []
        for q, gq in qp11.groupby("quota"):
            cells = [f"{q:g}"]
            for fam in fams:
                gf = gq[gq["family"] == fam]
                lm = gf.groupby("task_id")["L"].mean().mean() * 1000
                ties = int(gf["all28"].sum())
                cells.extend([f"{lm:.2f}", f"{ties}"])
            q_lines.append(" & ".join(cells) + " \\\\")
        (PAPER_ASSETS_DIR / "quotas.tex").write_text("\n".join(q_lines) + "\n", encoding="utf-8")

    # 5. triple.tex
    r3 = pd.read_csv(EVALUATION_DIR / "exp2_nomination_r3_summary.csv")
    r3_m = r3[(r3["pool"] == "main") & (r3["metric"] == "L")]
    tr_lines = []
    for fam in fams:
        for k_idx, stg in [(1, "k1_one_withdrawal"), (2, "k2_two_withdrawals")]:
            rr = r3_m[(r3_m["family"] == fam) & (r3_m["stage"] == stg)].iloc[0]
            proxy_s = "---" if k_idx == 1 else f"{float(rr['step1_proxy'])*1000:.2f}"
            tr_lines.append(
                f"{fam_titles[fam]} & {k_idx} & {rr['initial']*1000:.2f} & {rr['restricted']*1000:.2f} & {rr['all']*1000:.2f} & {rr['mean']*1000:.2f} & {rr['center']*1000:.2f} & {proxy_s} \\\\"
            )
    (PAPER_ASSETS_DIR / "triple.tex").write_text("\n".join(tr_lines) + "\n", encoding="utf-8")

    # Simulation A and B are summarized independently of the benchmark pool.
    sim_a = SIMULATIONS_DIR / "simA_summary.csv"
    sim_b = SIMULATIONS_DIR / "simB_summary.csv"
    if sim_a.is_file() and sim_b.is_file():
        (PAPER_ASSETS_DIR / "simulation.tex").write_text(
            simulation_table(pd.read_csv(sim_a), pd.read_csv(sim_b)), encoding="utf-8"
        )

    # Earlier releases stored the simulation reference in supplementary/.
    sim_reference = SIMULATIONS_DIR / "simA_reference_summary.csv"
    if not sim_reference.is_file():
        sim_reference = SUPPLEMENTARY_DIR / sim_reference.name
    if (SUPPLEMENTARY_DIR / "cross_reference_panels.csv").exists() and sim_reference.is_file():
        cr = pd.read_csv(SUPPLEMENTARY_DIR / "cross_reference_panels.csv")
        cr11 = cr[cr["task_id"].isin(main_ids) & (cr["regime"] == "pc") & (cr["metric"] == "L")]
        cref_lines = []
        for fam in fams:
            gf = cr11[cr11["family"] == fam]
            for idx_t, tgt in enumerate(["G", "H"]):
                gt = gf[gf["target"] == tgt]
                sg = gt.groupby("task_id")["G_all"].mean().mean() * 1000
                sh = gt.groupby("task_id")["H_all"].mean().mean() * 1000
                hm_g = gt.groupby("task_id")["H_minus_G"].mean().mean() * 1000
                if idx_t == 0:
                    chg = int(gt["changed"].sum())
                    cref_lines.append(
                        f"{fam_titles[fam]} & ${tgt}$ & {sg:.2f} & {sh:.2f} & {fmt_num(hm_g)} & {chg} \\\\"
                    )
                else:
                    cref_lines.append(f" & ${tgt}$ & {sg:.2f} & {sh:.2f} & {fmt_num(hm_g)} & \\\\")

        sim_ref = pd.read_csv(sim_reference)
        sr95 = sim_ref[(np.isclose(sim_ref["rho"], 0.95)) & (sim_ref["metric"] == "L")]
        for idx_t, tgt in enumerate(["G", "H"]):
            rt = sr95[sr95["target"] == tgt].iloc[0]
            sg = rt["G_all"] * 1000
            sh = rt["H_all"] * 1000
            hm_g = rt["H_minus_G"] * 1000
            if idx_t == 0:
                chg = int(rt["changed"])
                cref_lines.append(
                    f"A, $\\rho=0.95$ & ${tgt}$ & {sg:.2f} & {sh:.2f} & {fmt_num(hm_g)} & {chg} \\\\"
                )
            else:
                cref_lines.append(f" & ${tgt}$ & {sg:.2f} & {sh:.2f} & {fmt_num(hm_g)} & \\\\")
        (PAPER_ASSETS_DIR / "compare-ref.tex").write_text("\n".join(cref_lines) + "\n", encoding="utf-8")

    # =========================================================================
    # GNUPLOT DEFAULT PALETTE & LEGEND FIGURES (Figures 1, 2, 3)
    # =========================================================================
    apply_gnuplot_rc()

    # -------------------------------------------------------------------------
    # FIGURE 1: paired-risk.pdf (Joint deletion & Advance nomination contrasts)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.38))
    fig.subplots_adjust(left=0.135, right=0.985, bottom=0.19, top=0.88, wspace=0.38)

    fam_colors = {"linear": GP_LT1, "cart": GP_LT2, "lgbm": GP_LT3}
    fam_markers = {"linear": "o", "cart": "s", "lgbm": "^"}
    offsets = {"linear": 0.22, "cart": 0.0, "lgbm": -0.22}

    # Panel (a)
    ax = axes[0]
    style_gnuplot_ax(ax, "both")
    comp_a = [
        ("joint", "Center"),
        ("two_views", "Endpoints"),
        ("banzhaf", "Banzhaf"),
        ("coupled", "Box"),
    ]
    y_pos_a = np.arange(len(comp_a))[::-1]
    ax.axvline(0.0, color=GP_BLACK, linestyle=(0, (2.2, 2.0)), lw=0.7, zorder=1)
    for idx_r, (rk, _) in enumerate(comp_a):
        y0 = y_pos_a[idx_r]
        for fam in fams:
            row = get_u(fam, "pc", "L", rk)
            m_val = float(row["diff"]) * 1000
            lo_val = float(row["lo95"]) * 1000
            hi_val = float(row["hi95"]) * 1000
            yy = y0 + offsets[fam]
            ax.errorbar(
                m_val,
                yy,
                xerr=[[max(0.0, m_val - lo_val)], [max(0.0, hi_val - m_val)]],
                fmt=fam_markers[fam],
                color=fam_colors[fam],
                mfc="white",
                mec=fam_colors[fam],
                mew=1.0,
                ms=3.9,
                lw=1.05,
                capsize=2.1,
                capthick=0.85,
                zorder=3,
            )
    ax.set_yticks(y_pos_a)
    ax.set_yticklabels([c[1] for c in comp_a])
    ax.set_ylim(-0.58, len(comp_a) - 0.42)
    ax.set_xlim(-6.8, 6.8)
    ax.set_xticks([-6, -3, 0, 3, 6])
    ax.set_xticklabels([r"$-6$", r"$-3$", "0", "3", "6"])
    ax.set_xlabel(r"Segment $-$ comparator")
    ax.set_title("(a) Joint deletion", loc="left", pad=5)

    # Panel (b)
    ax = axes[1]
    style_gnuplot_ax(ax, "both")
    comp_b = [
        ("initial", "Initial"),
        ("restricted", "Restricted"),
        ("mean", "Mean"),
        ("center", "Center"),
    ]
    y_pos_b = np.arange(len(comp_b))[::-1]
    ax.axvline(0.0, color=GP_BLACK, linestyle=(0, (2.2, 2.0)), lw=0.7, zorder=1)
    for idx_r, (mk, _) in enumerate(comp_b):
        y0 = y_pos_b[idx_r]
        for fam in fams:
            m_val, lo_val, hi_val = fig1b_data[fam][mk]
            yy = y0 + offsets[fam]
            ax.errorbar(
                m_val,
                yy,
                xerr=[[max(0.0, m_val - lo_val)], [max(0.0, hi_val - m_val)]],
                fmt=fam_markers[fam],
                color=fam_colors[fam],
                mfc="white",
                mec=fam_colors[fam],
                mew=1.0,
                ms=3.9,
                lw=1.05,
                capsize=2.1,
                capthick=0.85,
                zorder=3,
            )
    ax.set_yticks(y_pos_b)
    ax.set_yticklabels([c[1] for c in comp_b])
    ax.set_ylim(-0.58, len(comp_b) - 0.42)
    ax.set_xlim(-4.2, 5.2)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_xticklabels([r"$-4$", r"$-2$", "0", "2", "4"])
    ax.set_xlabel(r"All $-$ comparator")
    ax.set_title("(b) Advance nomination", loc="left", pad=5)

    fig1_handles = [
        Line2D([0], [0], color=fam_colors["linear"], marker="o", mfc="white", mec=fam_colors["linear"], mew=1.0, lw=1.05, ms=4.0, label="Linear"),
        Line2D([0], [0], color=fam_colors["cart"], marker="s", mfc="white", mec=fam_colors["cart"], mew=1.0, lw=1.05, ms=4.0, label="CART"),
        Line2D([0], [0], color=fam_colors["lgbm"], marker="^", mfc="white", mec=fam_colors["lgbm"], mew=1.0, lw=1.05, ms=4.0, label="LightGBM"),
    ]
    add_gnuplot_key(axes[1], fig1_handles, loc="upper right", fontsize=7.8)
    fig.savefig(PAPER_ASSETS_DIR / "paired-risk.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIGURE 2: withdrawals.pdf (Breast Cancer Fold-0 across Linear, CART, LightGBM)
    # -------------------------------------------------------------------------
    bc = pd.read_csv(EVALUATION_DIR / "fig2_breast_cancer_profile.csv")
    group_names = [
        "1  Radius",
        "2  Concave points",
        "3  Texture",
        "4  Texture SE",
        "5  Smoothness",
        "6  Compactness",
        "7  Symmetry",
        "8  Compactness SE",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.38), sharey=True)
    fig.subplots_adjust(left=0.225, right=0.985, bottom=0.20, top=0.88, wspace=0.12)

    panel_specs = [
        (axes[0], "linear", "(a) Linear"),
        (axes[1], "cart", "(b) CART"),
        (axes[2], "lgbm", "(c) LightGBM"),
    ]
    y_rows = np.arange(8)[::-1]
    xt_raw = np.array([0.0, 1.0, 9.0, 36.0])
    xt_pos = np.sqrt(xt_raw)

    for ax, fam, ptitle in panel_specs:
        style_gnuplot_ax(ax, "both")
        sub = bc[bc["family"] == fam].sort_values("group")
        x0 = np.sqrt(np.maximum(0.0, sub["initial_cost"].to_numpy(dtype=float) * 1000.0))
        x1 = np.sqrt(np.maximum(0.0, sub["conditional_cost"].to_numpy(dtype=float) * 1000.0))
        for k in range(8):
            ax.plot([x0[k], x1[k]], [y_rows[k], y_rows[k]], color="#555555", lw=1.0, zorder=2)
        ax.plot(
            x0,
            y_rows,
            ls="",
            marker="o",
            ms=4.3,
            mfc="white",
            mec=GP_LT1,
            mew=1.1,
            zorder=3,
        )
        ax.plot(
            x1,
            y_rows,
            ls="",
            marker="s",
            ms=3.8,
            mfc=GP_LT2,
            mec=GP_LT2,
            mew=0.9,
            zorder=4,
        )
        ax.set_xlim(-0.35, 6.35)
        ax.set_xticks(xt_pos)
        ax.set_xticklabels(["0", "1", "9", "36"])
        ax.set_ylim(-0.6, 7.6)
        ax.set_title(ptitle, loc="left", pad=5)

    axes[0].set_yticks(y_rows)
    axes[0].set_yticklabels(group_names)
    axes[1].set_xlabel(r"Validation cost ($\times 10^{-3}$, square-root scale)")

    fig2_handles = [
        Line2D([0], [0], ls="", marker="o", ms=4.3, mfc="white", mec=GP_LT1, mew=1.1, label="Initial cost"),
        Line2D([0], [0], ls="", marker="s", ms=3.8, mfc=GP_LT2, mec=GP_LT2, mew=0.9, label="Worst cond."),
    ]
    add_gnuplot_key(axes[2], fig2_handles, loc="lower right", fontsize=7.5)
    fig.savefig(PAPER_ASSETS_DIR / "withdrawals.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIGURE 3: substitution.pdf (Sim A linear rho sweep & Sim B nonlinear)
    # -------------------------------------------------------------------------
    simA_c = pd.read_csv(SIMULATIONS_DIR / "simA_contrasts.csv")
    simB_c = pd.read_csv(SIMULATIONS_DIR / "simB_contrasts.csv")

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(5.5, 2.38))
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.19, top=0.88, wspace=0.35)

    contrast_specs = [
        ("all", "initial", r"All $-$ Initial", GP_LT1, "-", "o"),
        ("all", "restricted", r"All $-$ Restricted", GP_LT2, "--", "s"),
        ("all", "mean", r"All $-$ Mean", GP_LT3, "-.", "^"),
    ]

    # Panel (a): Linear response rho sweep (metric == "L")
    style_gnuplot_ax(ax_a, "both")
    ax_a.axhline(0.0, color=GP_BLACK, linestyle=(0, (2.2, 2.0)), lw=0.7, zorder=1)
    sub_a = simA_c[(simA_c["family"] == "linear") & (simA_c["metric"] == "L")]
    for left, right, lbl, col, ls, mk in contrast_specs:
        d = sub_a[(sub_a["left"] == left) & (sub_a["right"] == right)].sort_values("rho")
        x = d["rho"].to_numpy(dtype=float)
        y = d["delta"].to_numpy(dtype=float) * 1000.0
        lo = d["low"].to_numpy(dtype=float) * 1000.0
        hi = d["high"].to_numpy(dtype=float) * 1000.0
        ax_a.fill_between(x, lo, hi, facecolor=col, alpha=0.14, lw=0, zorder=1)
        ax_a.plot(
            x,
            y,
            color=col,
            ls=ls,
            lw=1.15,
            marker=mk,
            ms=3.5,
            mfc="white",
            mec=col,
            mew=0.95,
            zorder=3,
        )
    ax_a.set_xlim(-0.03, 1.03)
    ax_a.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_a.set_xticklabels(["0", ".25", ".50", ".75", "1"])
    ax_a.set_ylim(-16.5, 1.6)
    ax_a.set_yticks([-16, -12, -8, -4, 0])
    ax_a.set_yticklabels([r"$-16$", r"$-12$", r"$-8$", r"$-4$", "0"])
    ax_a.set_xlabel(r"Proxy correlation $\rho$")
    ax_a.set_ylabel("Paired cost difference")
    ax_a.set_title("(a) Linear response", loc="left", pad=5)

    fig3_handles = [
        Line2D([0], [0], color=col, ls=ls, lw=1.15, marker=mk, ms=3.7, mfc="white", mec=col, mew=0.95, label=lbl)
        for (_, _, lbl, col, ls, mk) in contrast_specs
    ]
    add_gnuplot_key(ax_a, fig3_handles, loc="lower left", fontsize=7.6)

    # Panel (b): Nonlinear response at rho = 0.90 (metric == "L")
    style_gnuplot_ax(ax_b, "both")
    ax_b.axvline(0.0, color=GP_BLACK, linestyle=(0, (2.2, 2.0)), lw=0.7, zorder=1)
    sub_b = simB_c[simB_c["metric"] == "L"]
    y_fams = np.arange(len(fams))[::-1]
    c_offsets = [0.22, 0.0, -0.22]
    for f_idx, fam in enumerate(fams):
        y0 = y_fams[f_idx]
        sf = sub_b[sub_b["family"] == fam]
        for c_idx, (left, right, _, col, _, mk) in enumerate(contrast_specs):
            rr = sf[(sf["left"] == left) & (sf["right"] == right)].iloc[0]
            m_val = float(rr["delta"]) * 1000.0
            lo_val = float(rr["low"]) * 1000.0
            hi_val = float(rr["high"]) * 1000.0
            yy = y0 + c_offsets[c_idx]
            ax_b.errorbar(
                m_val,
                yy,
                xerr=[[max(0.0, m_val - lo_val)], [max(0.0, hi_val - m_val)]],
                fmt=mk,
                color=col,
                mfc="white",
                mec=col,
                mew=0.95,
                ms=3.8,
                lw=1.05,
                capsize=2.1,
                capthick=0.85,
                zorder=3,
            )
    ax_b.set_yticks(y_fams)
    ax_b.set_yticklabels([fam_titles[f] for f in fams])
    ax_b.set_ylim(-0.58, len(fams) - 0.42)
    ax_b.set_xlim(-18.2, 1.5)
    ax_b.set_xticks([-16, -12, -8, -4, 0])
    ax_b.set_xticklabels([r"$-16$", r"$-12$", r"$-8$", r"$-4$", "0"])
    ax_b.set_xlabel("Paired cost difference")
    ax_b.set_title("(b) Nonlinear response", loc="left", pad=5)

    fig.savefig(PAPER_ASSETS_DIR / "substitution.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)

    print(f"Updated 11-task LaTeX tables and Gnuplot-styled Figures 1-3 in {PAPER_ASSETS_DIR}")


if __name__ == "__main__":
    main()
