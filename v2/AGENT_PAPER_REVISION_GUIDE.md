# Agent Paper Revision Specification (`MinPI` Empirical Refactoring v2)

This specification instructs an AI coding agent on how to update **both** LaTeX manuscripts in this repository (`paper/` and `icml/`) using the completed empirical outputs in `v2/outputs/`.

Read this entire file **and** inspect the actual CSV/TeX outputs in `v2/outputs/` before editing any `.tex` files. **Never invent or approximate numbers—read every reported figure directly from `v2/outputs/stage2/*.csv`, `v2/outputs/stage3/*.csv`, and `v2/outputs/paper_assets/*.tex`.**

---

## 1. Hard Invariants & Page-Budget Rules

1. **DO NOT modify core theory in Sections 2 and 3**:
   - Keep **Theorems 1–5**, **Proposition 1**, **Algorithm 1**, and **Equations (1)–(10)** mathematically unchanged (preserve all labels `\label{eq:...}`, `\label{thm:...}`, `\label{alg:segment}`).
   - **One permitted space-saving relocation (~0.4 page)**: To fit the expanded three-model empirical tables cleanly within the **8-page main body**, move the constructive `\begin{proof}...\end{proof}` of **Theorem 2** (in `paper/identification.tex` and the corresponding lines in `icml/icml-review.tex`) to **Appendix A** (note that Appendix A already proves Theorem S1, which generalizes Theorem 2 to $u(\varnothing)=e$; in Section 2.3 right after Theorem 2, write a concise 1–2 sentence pointer such as: *"Appendix~\ref{app:ident} proves Theorem~\ref{thm:sharp-interval} as the $e=0$ case of Theorem~\ref{thm:empty}."* — adjust the label prefix `appendix:app:ident` / `appendix:thm:empty` in `icml/icml-review.tex`).
2. **Dual-Manuscript Synchronization (Mandatory)**:
   - **`paper/`** (1-column `icomp2026_conference` signed version):
     - Main body: `paper/main.tex` (`\input`s `abstract.tex`, `commitment.tex`, `identification.tex`, `solvers.tex`, `regret-study.tex`, then `\clearpage` + `declarations.tex` + bibliography). **Pages 1–8 must contain the entire main paper through Section 5 Discussion**; Impact Statement, AI Disclosure, and References start on page 9 after `\clearpage`.
     - Supplement: `paper/supplement.tex`.
     - Graphics format in `paper/`: vector **`.pdf`** (`fig1_regret_and_forest.pdf`, `fig2_breast_cancer_lollipop.pdf`, `fig3_simulations_mechanism.pdf`).
   - **`icml/`** (2-column `icml2027` anonymous combined review version):
     - Single file: `icml/icml-review.tex` (main body + `\clearpage\label{review:extras}` Impact/AI/References + `\clearpage\appendix` Supplement). **Main body through Section 5 Discussion must fit within pages 1–8**!
     - Graphics format in `icml/`: 300-DPI **`.png`** (`fig1_regret_and_forest.png`, `fig2_breast_cancer_lollipop.png`, `fig3_simulations_mechanism.png`).
   - Run `python -B v2/run_v2.py sync-assets` first to copy all generated `.tex`/`.pdf` assets from `v2/outputs/paper_assets/` into `paper/` and `.tex`/`.png` assets into `icml/`.

---

## 2. Inventory of Empirical Outputs in `v2/outputs/`

Before drafting text, inspect these exact files:

1. **Benchmark Pool & Signal Health Check (`v2/outputs/stage2/health_check_tasks.csv` & `paper_assets/app_tab_health_check.tex`)**:
   - Lists all 14 unified candidate real tasks (`abalone`, `anes96`, `breast_cancer`, `credit_card_fraud` [1:4 stratified undersampled, $N=2{,}460$], `diabetes`, `digits`, `fair`, `gisette`, `isolet`, `madelon`, `randhie`, `spambase`, `star98`, `wine`).
   - Columns include `n_total`, `p_raw`, `tst_cohort_min`, `tst_cohort_max`, `group_size_mean`, `group_size_range`, `max_inter_group_cca`, `u_empty_tst`, `u_full_{linear,cart,lgbm}`, `delta_u_{linear,cart,lgbm}`, and `admitted_main` (`pool == "main"` iff $N_{\text{total}} \ge 350$ and $\max_f \Delta u_f \ge 0.02$).
   - Check how many tasks entered `main` (and which tasks entered `small_sample` or `low_signal` for the Appendix sensitivity analysis). **Eliminate all old prose splitting benchmarks into "10 original tasks + 4 additional tasks".**

2. **Experiment 1 — Upstream Pairwise Regret & Menu Variance Decomposition ($n=8, r=2$)**:
   - `v2/outputs/stage2/exp1_upstream_summary.csv`: Task-averaged test losses (multiply by $10^3$ when quoting in $\times 10^{-3}$ units!) across `family in {linear, cart, lgbm}`, `regime in {pc, random}`, `metric in {Rv, Fixed, L, Delete, Choose}`, with 50,000 paired task-level bootstrap `diff` (`Segment - comparator`), `se`, `lo95`, `hi95`, `lo975`, `hi975`, and `wins/ties/losses`.
   - `v2/outputs/stage2/exp1_certificates.csv`: Interior share risk increases, optimal set changes, Theorem 4 certified panel counts, and median solver times (`endpoints_ms`, `segment_ms`, `index_ms`) across all three model families.
   - Rendered assets:
     - `tab1_upstream_main.tex` (Main Table 1: 8 core rules — `Segment`, `Endpoints`, `Center`, `Box`, `Banzhaf`, `Robust Banzhaf`, `Shapley`, `Threshold MinPI` — across `Linear`, `CART`, `LightGBM`, with $\bar{u}_N$ and $\overline{\Delta u}$ in each family header).
     - `fig1_regret_and_forest.{pdf,png}` (Main Figure 1: share loss curves $t \in [0, 1]$ for Linear & LightGBM + 3-family paired contrast forest plot across $R_v$, Fixed, and Locked $L$).
     - `app_tab_upstream_full11.tex` (Appendix complete 11-rule table adding `Min. marginal`, `Singleton`, `Uniform`).
     - `app_tab_small_sample.tex` (Appendix small-sample sensitivity table for $N_{\text{total}} < 350$ tasks).

3. **Experiment 2 — Downstream Advance Nomination ($r=2$ Main + $g \ge c_I$ Certificate + Target $H$ + Zero-Cost $r=3$ Multi-Step Extension)**:
   - `v2/outputs/stage2/exp2_nomination_r2_summary.csv` & `exp2_nomination_r2_contrasts.csv`: Nomination costs across `Initial`, `Restricted`, `All`, `Mean`, `Center` under **all three deployment regimes: `Rv`, `Fixed` (midpoint fixed menu), and `L` (share-adaptive locked menu)**.
   - `v2/outputs/stage2/fig2_breast_cancer_profile.csv` & `fig2_breast_cancer_lollipop.{pdf,png}`: Breast Cancer Fold-0 initial vs. conditional cost jump ($-P_i^{(0)}$ to $-P_i^{(1)}$) and worst withdrawal $h$, comparing `Linear` vs. `LightGBM` side by side.
   - `v2/outputs/stage2/exp2_cert_g_ci_summary.csv`: Proportion of validation panels certified by Section 5's sufficient condition $g \ge c_I$ (no search outside initial optimal set $I$ needed), plus actual test gains of `All` over `Restricted` on $g < c_I$ panels.
   - `v2/outputs/stage2/exp2_nomination_r3_summary.csv` & `exp2_r3_monotonicity_summary.csv` & `app_tab_r3_and_certificates.tex`: Zero-fitting-cost $r=3$ sequential deletion evaluation ($\binom{8}{3}=56$ triples), verifying Theorem 1 monotonicity ($0 \le -P_i^{(0)} \le -P_i^{(1)} \le -P_i^{(2)}$) and multi-step advance nomination under $R_v$, `Fixed`, and `L`.
   - `v2/outputs/stage2/exp2_target_H_summary.csv`: Directional reference target $H$ (`H-All minus G-All` and count of changed nominee sets) across the three families.

4. **Experiment 3 — Unified 500-Seed Controlled Substitution Simulations (Sim A & Sim B)**:
   - **Eliminate all old prose contrasting "Original simulation" vs. "New simulation".** There is now a single unified 500-seed paired protocol ($n_{\text{fit}}=256$, $n_{\text{val},A}=n_{\text{val},D}=128$):
     - **Simulation A (`v2/outputs/stage3/simA_summary.csv`, `simA_contrasts.csv`)**: Four Gaussian linear signal–proxy pairs scanning 12 correlations $\rho \in \{0, 0.1, \dots, 0.95, 0.99\}$ with exact closed-form Gaussian population clipped utility, decomposing `All minus Initial` into tie-breaking (`Restricted minus Initial`) and global search (`All minus Restricted`).
     - **Simulation B (`v2/outputs/stage3/simB_summary.csv`, `simB_contrasts.csv`, `simB_seeds.csv`)**: Nonlinear two-sided abnormal reference-range thresholds ($|X_{2m-1}| > \tau_{0.75}$) + pathway sign interactions at $\rho = 0.90$, comparing `Linear`, `CART`, and `LightGBM` on the exact same 500 datasets (evaluated on 10,000-row population samples). Highlights how `Linear` severely underfits ($\Delta u \approx 0$) and misses substitution exposure, whereas `CART` and `LightGBM` achieve high $u_N$ and large nomination cost reductions.
   - Rendered assets:
     - Included directly in `tab2_nomination_main.tex` (Main Table 2) alongside the real benchmark tasks!
     - `fig3_simulations_mechanism.{pdf,png}` (Main Figure 3: left = Sim A correlation sweep decomposition; right = Sim B empirical CDF of `All minus Initial` across Linear, CART, LightGBM).

---

## 3. Section-by-Section Rewrite Checklist

### A. Abstract (`paper/abstract.tex` and `icml/icml-review.tex` `\begin{abstract}...\end{abstract}`)
- Keep the sharp 1-paragraph clinical motivation and Proposition 1 six-panel summary.
- Update the empirical summary sentences to reflect:
  1. Unified evaluation across three predictor families (tuned $L_2$-linear, shallow CART, shallow LightGBM) under reselection ($R_v$), fixed midpoint menus (`Fixed`), and share-adaptive locked menus ($L$).
  2. Headline percentage/absolute nomination cost reductions in the 500-seed linear ($\rho=0.95$) and nonlinear ($\rho=0.90$) substitute simulations and on the unified real benchmark pool.

### B. Section 4 (`paper/regret-study.tex` and `icml/icml-review.tex` `\section{Empirical evaluation}`)
Organize cleanly into **4.1 Design and comparisons**, **4.2 What does the deletion preserve?**, and **4.3 Which group should be named in advance?**:

1. **Section 4.1 Design and comparisons**:
   - State the unified 14-candidate benchmark audit protocol: 5 rotating folds (2 fit / 2 validation / 1 test, identical inputs grouped together), 1:4 stratified undersampling fixed prior to splitting on extreme-imbalance Fraud ($N=2{,}460$), admission rule $N_{\text{total}} \ge 350$ and $\max_{\text{family}} \Delta u \ge 0.02$ (give exact admitted task count from `health_check_tasks.csv`; two sentences summarizing the audit, pointing to the Appendix health-check & small-sample sensitivity tables).
   - State strict cross-model pairing: all three predictor families share the exact same fold rows, fit standardization, fit response variance $\sigma_{\text{fit}}^2$, fit PC1 median split (`PC`) and size-matched `Random` control, and 8 correlation-bisected feature groups (with Abalone indicators kept together and inter-group canonical correlations reported in the Appendix).
   - Concisely specify the **three predictor families** (`Linear`: 3-fold inner CV over $\{10^{-2},\dots,10^2\}$ on $S=N$ with subset scaling $\lambda_S = \lambda_N\sqrt{p_S/p_N}$, multinomial L-BFGS logistic / free-intercept ridge; `CART`: depth-4 tree with $\text{min\_samples\_leaf}=\max(5,\lceil 0.03 n_{\text{fit}}\rceil)$ and Laplace leaf smoothing $(c_k+0.5)/(\sum_j c_j + 0.5K)$; `LightGBM`: 50 depth-3, 7-leaf trees at learning rate 0.08, subsample 0.8), strictly aligned empty-set empirical prior at $S=\varnothing$, and unified sample-level utilities: Brier utility $1 - \frac{1}{2}\|\hat{p} - y_{\text{onehot}}\|_2^2$ for classification (no simplex projection needed) and $1 - \min\{1, (y - \hat{y})^2 / \sigma_{\text{fit}}^2\}$ for regression.
   - Define the 8 core joint deletion rules shown in Table 1 (`Segment`, `Endpoints`, `Center`, `Box`, `Banzhaf`, `Robust Banzhaf`, `Shapley`, `Threshold MinPI`), noting `Min. marginal`, `Singleton`, and `Uniform` in the Appendix full table, and the three deployment regimes ($R_v$, `Fixed`, and `Locked` $L = \text{Delete} + \text{Choose}$).

2. **Section 4.2 What does the deletion preserve? (Table 1 + Figure 1)**:
   - Include `tab1_upstream_main.tex` as **Table 1** (10 columns: `Rule`, `$R_v$`, `Fixed`, `Mean` [$L$], `SE`, `W/T/L`, `Delete`, `Choose`, `Median`, `Random`; adjust `\footnotesize`/`\scriptsize` and `\tabcolsep` so it fits with zero Overfull `\hbox`!).
   - Include `fig1_regret_and_forest` as **Figure 1**.
   - Interpret the empirical pattern directly from `exp1_upstream_summary.csv`:
     - Compare `Delete` vs. `Choose` across `Linear`, `CART` (high single-tree selection variance at extreme shares $t \in \{0, 1\}$), and `LightGBM` (low-variance ensemble), and compare `Fixed` vs. `L` vs. $R_v$.
     - Report interior share risk increases, optimal-set changes, Theorem 4 certified counts, and median solver runtimes from `exp1_certificates.csv`.

3. **Section 4.3 Which group should be named in advance? (Table 2 + Figures 2 & 3)**:
   - **Breast Cancer diagnostic case (Figure 2)**: include `fig2_breast_cancer_lollipop` and quote exact group initial/conditional costs, worst withdrawals $h$, and $g$ vs. $c_I$ for `Linear` and `LightGBM` from `fig2_breast_cancer_profile.csv`.
   - **Real benchmarks & Section 5 certificate (Table 2 top)**: include `tab2_nomination_main.tex` as **Table 2** (reporting `$R_v$`, `Fixed`, and `$L$` across `Initial`, `Restricted`, `All`, `Mean`, `Center`). Highlight the role of `Fixed` menu deployment alongside `Segment` risk nomination (`Restricted` / `All`), and report the exact $g \ge c_I$ trigger rates and conditional gains on $g < c_I$ panels across the three families from `exp2_cert_g_ci_summary.csv`.
   - **Controlled substitution mechanisms (Table 2 bottom + Figure 3)**: include `fig3_simulations_mechanism` as **Figure 3**. Discuss **Simulation A** ($\rho \in [0, 0.99]$ monotone amplification and tie-breaking share at $\rho=0.95$) and **Simulation B** ($\rho = 0.90$ nonlinear thresholds/interactions where `Linear` underfits with $\Delta u \approx 0$ while `CART` and `LightGBM` achieve high $u_N$ and large nomination savings).
   - **Multi-step $r = 3$ extension & reference target $H$ (1 concise paragraph each)**:
     - Report the zero-fitting-cost $r = 3$ results from `exp2_r3_monotonicity_summary.csv` and `exp2_nomination_r3_summary.csv` (empirically illustrating Theorem 1's $-P_i^{(0)} \le -P_i^{(1)} \le -P_i^{(2)}$ progression and multi-step nomination gains).
     - Report target $H$ (`H-All minus G-All` and changed panel counts) from `exp2_target_H_summary.csv`.

### C. Section 5 Discussion
- Keep concise; anchor the $g \ge c_I$ stopping test in the empirical certification rate across the three model families.

### D. Supplement / Appendix (`paper/supplement.tex` and `icml/icml-review.tex` `\appendix`)
- In **Appendix A**, ensure the proof of Theorem 2 is cleanly covered (either explicitly or via Theorem S1 at $e=0$).
- Update/add an integrated empirical supplement section incorporating the 4 generated appendix tables:
  1. `app_tab_health_check.tex` (14-task benchmark admission, sample/cohort sizes, feature group sizes, max inter-group CCA correlations, and $u_\varnothing, u_N, \Delta u$ across Linear, CART, LightGBM);
  2. `app_tab_upstream_full11.tex` (complete 11-rule upstream evaluation across all 3 predictor families);
  3. `app_tab_small_sample.tex` (small-sample sensitivity analysis for $N_{\text{total}} < 350$ tasks);
  4. `app_tab_r3_and_certificates.tex` ($r=3$ sequential deletion & Section 5 $g \ge c_I$ summary across all 3 predictor families).

---

## 4. Final Compilation & Verification Protocol

After editing both `paper/` and `icml/`, run:

```bash
cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex && latexmk -pdf -interaction=nonstopmode -halt-on-error supplement.tex
cd ../icml && latexmk -pdf -interaction=nonstopmode -halt-on-error icml-review.tex
```

Verify all 4 checks before finishing:
1. **Zero undefined references or citations** (`grep -i "undefined" paper/main.log paper/supplement.log icml/icml-review.log`).
2. **Zero table/margin overflow** (check `Overfull \hbox` in `main.log` and `icml-review.log`).
3. **Strict 8-page main-body limit**:
   - In `paper/main.pdf`, Section 5 Discussion ends on or before **page 8** (Impact Statement, AI Disclosure, and References begin on page 9).
   - In `icml/icml-review.pdf`, Section 5 Discussion ends on or before **page 8** (Impact Statement, AI Disclosure, References, and Appendix begin on page 9+).
4. **100% numerical fidelity**: Every number cited in the Abstract, Section 4, Section 5, and Appendix matches `v2/outputs/stage2/*.csv` and `v2/outputs/stage3/*.csv` to the stated rounding precision.
