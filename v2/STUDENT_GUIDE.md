# MinPI 第二版两阶段解耦实验 —— 学生运行指南

本目录（`v2/`）已完整实现论文第 4 节重构所需的**两阶段解耦实验流水线**（三类基模型 `Linear` / `CART` / `LightGBM`、14 个候选真实任务统一体检与准入、上游 $r=2$ 成对风险与菜单损失分解、下游 $r=2$ / $r=3$ 提前提名及 $g \ge c_I$ 判据统计、500 配对种子仿真 A & 仿真 B、以及全部 LaTeX 表格和 PDF/PNG 图表生成）。

所有新增脚本与输出均隔离在 `v2/` 内，**不会改动原始仓库的任何封存文件**。

---

## 一、 使用上级共享环境

本工作区的实验目录是 `Icomp`，解释器统一使用上级 `Paper/venv`。在 `Icomp` 中运行以下命令。已安装的依赖可以复用，运行前确认四项追加任务的原始文件位于 `data/statsmodels/datasets/`。

### Windows PowerShell

```powershell
$py = (Resolve-Path ..\venv\Scripts\python.exe).Path
& $py -m pip install -r v2/requirements-v2.txt
```

### Linux / macOS

```bash
source ../venv/bin/activate
python -m pip install -r v2/requirements-v2.txt
```

后续示例中的 `python` 代表上级共享环境的解释器。在 PowerShell 中使用 `& $py`，例如 `& $py -B v2/run_v2.py all --workers 8`。

---

## 二、 运行前快速自检（强烈建议先跑这两条，共约 30 秒）

1. **检查环境与 14 个本地数据集 SHA-256 完整性（约 2 秒）**：
   ```bash
   python -B v2/run_v2.py check
   ```
2. **冒烟测试（约 15 秒，在小数据单折 + 6 个仿真种子上跑通 Stage 1 → 4 全链路及画图）**：
   ```bash
   python -B v2/run_v2.py smoke --workers 4
   ```
   看到 `Smoke test passed!` 表示三个小任务和六个仿真种子的四阶段试运行通过。

*(可选)* 若想在跑全量 256 子集前先花 ~30 秒查看 14 个任务在三类基模型下的空模型 $u_\emptyset$ 与全模型 $u_N$ 体检表：
```bash
python -B v2/run_v2.py audit --workers 8
```

---

## 三、 正式运行全量实验并打包结果（一键命令）

将 `--workers 8` 改为你机器的**物理 CPU 核心数**（例如 8 核设 `8`、16 核服务器设 `16`；脚本内部已自动将每个进程的 BLAS/OpenMP/LightGBM 线程锁为 `1`，不会发生线程争抢）：

```bash
python -B v2/run_v2.py all --workers 8
```

### 各阶段说明与断点续跑机制
`all` 会依次自动执行以下 5 步（也可单独把 `all` 换成对应子命令分步执行）：

| 子命令 | 作用 | 8–16 核预计耗时 |
|---|---|---|
| `stage1` | 训练并缓存 14 个任务 × 5 折 × 3 类基模型 × 256 子集得分向量（Fraud 已固定 1:4 分层欠采样）。**支持断点续跑**：每跑完一个 `(task, fold)` 立即原子落盘到 `v2/outputs/stage1/`，中途断电重跑会自动跳过已完成面板（`Gisette` 与 `ISOLET` 维度/类别最高，耗时占大头，属正常现象）。 | 约 15–35 分钟 |
| `stage2` | 读取 Stage 1 缓存的 `(256,)` 向量：先严格锁定验证集决策与有理数菜单（生成 `lock.json` / `lock.sha256`），再按测试集信号做准入筛选（$N\ge 350$ 且 $\max\Delta u \ge 0.02$）、$r=2$ 上下游评估、50,000 次配对任务级 Bootstrap、$g\ge c_I$ 触发率、参照目标 $H$ 及零成本 $r=3$ 序列扩展。 | 约 5–15 秒 |
| `stage3` | 运行统一 500 配对种子的两组受控仿真：**仿真 A**（高斯线性信号-代理对，12 个 $\rho\in[0,0.99]$，解析总体风险）与 **仿真 B**（非线性参考区间阈值+交互替代对，$\rho=0.90$，Linear / CART / LightGBM 同数据对比）。 | 约 2–6 分钟 |
| `stage4` | 从 Stage 2/3 汇总表自动生成正文 Table 1–2、Figure 1–3（同时输出矢量 `.pdf` 与 300 DPI `.png`）及 4 张附录 LaTeX 表，保存在 `v2/outputs/paper_assets/`。 | 约 3 秒 |
| `package` | 自动将 `stage1`、`stage2`、`stage3`、`paper_assets` 打包为单个压缩包 `v2/outputs/v2_results_for_paper.zip` 并打印其 SHA-256。 | 约 2 秒 |

---

## 四、 原流程的结果包

实验全部跑完后，控制台末尾会打印：
```text
Packaged ... result files -> .../v2/outputs/v2_results_for_paper.zip
  Size   : ... MB
  SHA-256: ...
```
**`v2/outputs/v2_results_for_paper.zip`** 包含缓存的 256 维得分表、验证集决策锁、CSV 统计汇总、LaTeX 表格源码及 PDF/PNG 图表。单独执行 `& $py -B v2/run_v2.py package` 可重建该文件。计时字段和 ZIP 时间戳会影响文件摘要。

## 五、 复核旧实验、重建交互结果页

沿用上级共享解释器和原项目里的 `code/`、`data/`、`configs/` 与 `analysis/`。在 `Icomp` 或已解压的上一版完整复现目录中执行。若使用增量包，直接浏览其中的 `v2/outputs/results.html` 即可查看结果。复算时在原项目的副本中解压增量包，保留原始实验档案。

```powershell
$py = (Resolve-Path ..\venv\Scripts\python.exe).Path
& $py -B -X utf8 v2/replay_reference.py --workers 2
& $py -B -X utf8 v2/extend_v2.py
& $py -B -X utf8 v2/build_view.py
```

首条命令复算仿真 A 的 G/H 参照对照。第二条命令核对主实验和补充实验，生成 `outputs/extended/`。若重跑 Stage 2–4，请先更新原流程结果包，再执行补充复核。重跑计时会更新决策锁。若验证选择发生变化，脚本会停止，此时保留旧结果，在没有 `v2/outputs/` 的工作副本中复算。已有 Stage 1 缓存可被 `all` 复用，独立从头训练也应使用空输出目录。第三条命令重建结果页。

本地兼容修改位于 `stage3_simulations.py`。在 Windows 多进程下通过 `scipy.special` 模块调用 `ndtr`，沿用原来的高斯积分公式。补充分析口径见 [复核方案](SUPPLEMENT_PROTOCOL.md)。
