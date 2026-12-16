# 最终单一算法的选择与复现

论文使用 [`selector.chosen`](selector.py) 和 [`vote.c`](vote.c)。调用方式为 `chosen(X_train, y_train, task="classification", seed=1129)` 或 `task="regression"`。返回原始顺序的列索引和宽度、样本数、残差重排状态。开发接口 `select` 有预试参数，不能用它的默认值代替最终算法。

## 决策记录

- [前一阶段的候选比较](../loopgt/closing/writing-brief.md) 提供了内部参照。新实验的 `previous` 调用 `select_unadjusted`，即未增加对数惩罚的残差投票。它与已有的 `select_v6` 不是同一个入口。
- [设计记录](design.md) 和 [锁定记录](decision.md) 说明优先目标和缺陷处理。开发集合已经被多次用于设计。旧版本号、预试方案和内部参照均不进入英文稿的方法比较。
- [固定宽度预试](pilot.py) 在原 405 组中的 350 个稠密、小于等于 1024 列的配置上尝试共轭梯度重排。[选宽预试](width_screen.py) 比较连续的抽取次数和折扣。两次预试均复用历史分数，不能用于正式的时间对比。输出位于 `results/minpi-study/final-pilot-1215`。
- [首次全量测量](development/) 的原核保存在 [vote-before-rounding.c](development/vote-before-rounding.c)，对应运行号 `occupied-1215b`。这是一次数值诊断的存档。独立实现的 349 个宽度都一致，但 42 组列集合不同。截点附近相对票差最大 4.32e-14，重新拟合后最大绝对分差 0.04413。
- [论文全量结果](validated/) 使用 `rounded-1215`，先按双精度投票选宽，再将宽分支初始排名的票数舍入至 30 个二进制有效位。与首次测量相比，宽度全部相同，5 组换列，4 组得分提高、1 组下降。对比时间须在同一轮内进行。
- [额外验证](confirmation/) 使用 `rounded-confirm-1215`。7 个额外来源对应 8 个任务、3 个种子。两项音乐任务用同一设计矩阵，两个地理坐标都不参与选列。只用这组结果检查外推表现，不据此调参。
- [新建的 Lean 证明](lean/README.md) 从非负归一化权重出发，验证命题 1 的上下界、取整和可达性。其余命题保留英文稿中的数学证明。特征到权重、浮点实现和预测表现不在形式化验证范围内。

## 收尾验证

[核查记录](../../paper/minpi-lowdim/revisions/2026-12-16-closeout.md) · [离线复现包](../../paper/minpi-lowdim/single-peer-replication.zip) · [全量重放回执](replay_receipt.json)

全量重放使用原始输入、模型和评分程序，不覆盖原始计时。每次执行会更新回执。离线复现包只需本机编译器和相应软件环境即可拟合 64 组模拟和 3 组 Iris，另有全部结果的原始测量表和核验程序。打包命令会更新两个 ZIP 和源稿校验清单，需先编译并核准 PDF。

```powershell
.\thesis-python.ps1 -m research.lowdim.build_native
.\thesis-python.ps1 -m research.final_check.replay_simulations
.\thesis-python.ps1 -m research.final_check.replay_predictions
.\research\final_check\lean\replay.ps1
.\thesis-python.ps1 -m research.final_check.release
```

## 复现

在 `MastersThesis/history` 下执行。沿用项目已有的历史输入、实验归档、共享 Python 环境和 C11 编译器。复现需要已有的 426 组数据，不能只靠论文压缩包重训。使用新的输出目录和运行号，避免与存档混写。各计时过程应依次运行。

```powershell
.\thesis-python.ps1 -m pytest -q research/final_check
.\thesis-python.ps1 -m research.final_check.independent
.\thesis-python.ps1 -m research.final_check.benchmark results/minpi-study/repeat-426 --out results/minpi-study/repeat-426/paired
.\thesis-python.ps1 -m research.final_check.summarize results/minpi-study/repeat-426/paired
.\thesis-python.ps1 -m research.final_check.audit results/minpi-study/repeat-426/paired
.\thesis-python.ps1 -m research.final_check.benchmark results/minpi-study/repeat-24 --out results/minpi-study/repeat-24/paired --aux
.\thesis-python.ps1 -m research.final_check.summarize results/minpi-study/repeat-24/paired --aux
.\thesis-python.ps1 -m research.final_check.audit results/minpi-study/repeat-24/paired --aux
```

`independent` 只在缺失时下载 UCI 文件和 California housing，校验 UCI 文件的 SHA-256。每组包含七个计时臂，每臂两个进程，每个进程三次计时及一次预热。四项输入哈希、选中列、预测与决策值均做一致性检查。重跑的耗时与达标数可能因系统负载改变。`paired.csv` 保存每个进程的中位数，`clocks.csv.gz` 保存逐次计时，`protocol.json` 保存环境、哈希和进程记录，`comparisons.csv` 和 `cluster.csv` 保存比较和按标签重抽样的结果。`audit.csv` 中的替代宽度、显式重拟合和初选分数均属于离线诊断。

[论文、图表和核验入口](../../paper/minpi-lowdim/final/README.md)。
