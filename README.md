# Min-Marginal Power Indices for Multi-Objective Feature Selection

[论文及附录](paper/main.pdf) · [LaTeX 主文件](paper/main.tex) · [实验入口](v2/run_v2.py) · [源文件压缩包](packages/)

## 定稿

当前分支为 `icomp/2026`。两个原始 ZIP 均保存在 `packages/`。论文包中的 35 个文件位于 `paper/`，代码包中的 14 个文件位于 `v2/`。附录已合并到正文。原包内的说明沿用了早期目录名，本仓库的编译入口为 `paper/main.tex`。

## 实验与复核

`code/` 存放算法依赖和对应测试，`configs/` 提供数据配置。原始数据、实验输出和运行日志均在本地保存。新检出后，按 `configs/` 和 [数据加载脚本](v2/protocol.py) 的路径准备 `data/raw/` 和 `data/statsmodels/`，然后在 Icomp 目录使用上级共享环境。

```powershell
$py = (Resolve-Path ..\venv\Scripts\python.exe).Path
& $py -B v2/run_v2.py check
& $py -B -m pytest -q
& $py -B v2/run_v2.py smoke --workers 1
```

实验输出位于本地 `v2/outputs/`。复算配额表和参照表还需在 `v2/outputs/extended/` 下提供 `quota_panels.csv`、`cross_reference_panels.csv` 和 `simA_reference_summary.csv`。论文包已提供上述表格及外部基线表。完整复算需要安装 [v2 依赖](v2/requirements-v2.txt) 和 `loguru`，其中 `shapG` 与 `loguru` 不在基础环境检查范围内。

原版脚本 `paper-assets` 将图表生成到 `paper-v2/paper/`。先运行该步骤可为 `external` 准备输出目录。请在副本中使用 `sync-assets`，该命令会向 `paper/` 写入文件。

编译论文只需 `paper/` 目录内的文件和 LaTeX 环境，无需下载实验数据。
