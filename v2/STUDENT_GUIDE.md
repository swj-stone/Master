# MinPI 第二版两阶段解耦实验 —— 学生运行与论文修改指南

## 〇、 放置位置（重要！）

将收到的 **`v2` 文件夹**直接放进你本地原有的 **`MinPI` 项目根目录**下，使其与原有的 `code/`、`data/`、`configs/`、`paper/`、`icml/` 处于同一级目录：

```text
MinPI/
├── code/
├── configs/
├── data/
├── icml/
├── paper/
├── reproduce.py
└── v2/                         <-- 放在这里
    ├── STUDENT_GUIDE.md        <-- 本运行说明
    ├── AGENT_PAPER_REVISION_GUIDE.md  <-- 跑完实验后交给你的 AI Agent 改论文的完整指令书
    ├── requirements-v2.txt
    ├── run_v2.py
    ├── protocol.py
    ├── menus_and_eval.py
    ├── stage1_build_tables.py
    ├── stage2_evaluate_rules.py
    ├── stage3_simulations.py
    └── stage4_tables_figures.py
```

---

## 一、 环境准备（约 1 分钟）

建议使用 **Python 3.11–3.13**，在 `MinPI` 根目录下安装依赖（比旧版仅多了一个 `lightgbm`）：

### Linux / macOS (bash / zsh)
```bash
cd MinPI
python3 -m venv .venv_v2
source .venv_v2/bin/activate
pip install -U pip
pip install -r v2/requirements-v2.txt
```

### Windows (PowerShell)
```powershell
cd MinPI
py -3 -m venv .venv_v2
.\.venv_v2\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r v2/requirements-v2.txt
```

---

## 二、 运行前 30 秒快速自检

1. **检查目录位置、Python 依赖与 14 个本地数据集 SHA-256 完整性（约 2 秒）**：
   ```bash
   python -B v2/run_v2.py check
   ```
2. **全链路冒烟测试（约 15 秒，在小数据单折 + 6 个仿真种子上跑通 Stage 1 → 4 并生成测试表图）**：
   ```bash
   python -B v2/run_v2.py smoke --workers 4
   ```
   看到 `Smoke test passed!` 即代表环境完全正常。

*(可选)* 若想在跑全量 256 子集前先花 ~30 秒查看 14 个任务在三类模型下的空模型 $u_\emptyset$ 与全模型 $u_N$ 信号体检表：
```bash
python -B v2/run_v2.py audit --workers 8
```

---

## 三、 一键跑完全量实验

将 `--workers 8` 替换为你机器的**物理 CPU 核数**（例如 8 核设 `8`、16 核服务器设 `16`；代码内部已自动把每个子进程的 BLAS / OpenMP / LightGBM 线程数锁为 `1`，不会发生多线程争抢）：

```bash
python -B v2/run_v2.py all --workers 8
```

- **自动断点续跑**：`stage1` 每算完一个 `(task, fold)` 面板就会立即原子落盘到 `v2/outputs/stage1/`。如果中途关机或中断，重新运行上面的命令会自动跳过已算完的面板继续跑（`gisette` 5,000 维与 `isolet` 26 分类最耗时，属正常现象）。
- 全部完成后，结果会自动输出到：
  - `v2/outputs/stage1/`：14 个任务 × 5 折 × 3 类基模型的 `(256,)` 验证与测试得分表
  - `v2/outputs/stage2/`：准入体检表、严格验证集决策锁 `lock.json`、$r=2$ 上下游统计表、50,000 次 Bootstrap 置信区间、$g \ge c_I$ 触发率、参照目标 $H$ 及 $r=3$ 序列提名汇总 CSV
  - `v2/outputs/stage3/`：500 配对种子仿真 A（线性替代 $\rho$ 扫描）与仿真 B（非线性替代三模型对比）汇总 CSV
  - `v2/outputs/paper_assets/`：自动渲染好的正文 Table 1–2、Figure 1–3（`.pdf` + `.png`）及 4 张附录 LaTeX 表
  - `v2/outputs/v2_results_for_paper.zip`：上述全部成果的打包备份

---

## 四、 实验跑完后：让你的 AI Agent 自动修改并编译论文

本文件夹内已经为你写好了一份精确到每个文件、每张表图、每个公式编号和版面页数限制的 Agent 改稿规范：**`v2/AGENT_PAPER_REVISION_GUIDE.md`**。

等 `python -B v2/run_v2.py all --workers ...` 跑完后，在 `MinPI` 根目录下打开你的 Coding Agent（Claude Code / Codex / Cursor / Antigravity 等），**直接把下面这段话发给你的 Agent 即可**：

> 实验已经全部跑完，结果和生成的表图都在 `v2/outputs/` 目录下。请先完整阅读 `v2/AGENT_PAPER_REVISION_GUIDE.md` 以及 `v2/outputs/stage2/`、`v2/outputs/stage3/`、`v2/outputs/paper_assets/` 中的真实实验数据，然后严格按照 `v2/AGENT_PAPER_REVISION_GUIDE.md` 的要求，同步更新 `paper/`（单栏署名版正文与补充材料）和 `icml/`（双栏匿名合订版）两套 LaTeX 源码，并用 `latexmk -pdf` 编译验证：确保两套正文均严格不超过 8 页、所有正文数字与 CSV 完全一致、无任何编译错误或引用缺失。
