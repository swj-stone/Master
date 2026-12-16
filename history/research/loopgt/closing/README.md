# Single-peer 收尾复核

[英文写作提纲与推导](writing-brief.md) · [全 24 种方法](evidence/methods.csv) · [来源与计时汇总](evidence/panel-summary.json) · [逐配置](evidence/source-cases.csv) · [九轮同方法复核](evidence/archive-summary.csv) · [原始研究记录](../../group_peer/README.md)

2026-12-15。建议结束在这批划分上反复选择版本，开始写方法、理论边界和实验。论文版 V1、各选择器与既有计时全部保留。按原三项计数，未校正残差投票 V6 最值得作为精简候选，V8 提供精度参照，V15 与 V16 解释缩宽的代价。V6 和 V16 都缺少对强基线的稳定优势。暂不把候选算法写回论文。

## 原生工作流

在硕士项目的 `history/tmp/gt16` 下载 [LoopGT 官方主线 a0c8003](https://github.com/vectorsss/LoopGT/commit/a0c800316a5d895d3591fb72c1e0ec5c0ad6765e)，提交时间 2026-12-14 UTC，查询时与远端 HEAD 和 main 一致。旧版 [95ec5d0](../native/README.md) 和外部研究分支保留。隔离副本的本地域包提交为 `8522509b8bd74c0eaf7a0ce7ff46f4662d24acb6`。原生校准要求 Git 状态干净，故在独立工具副本内做一次本地提交。硕士项目索引未变，无推送或外部投递。

Lean 4.36.0 与 Mathlib `fc4f59e577feb1a4956671bc04ac18aaaf8cd842` 延用原清单，复制本地编译依赖。新版启动模块在 Windows 上导入 Unix 文件锁，运行器只在 Windows 子进程路径下提供 [msvcrt 锁适配](win32/fcntl.py)。原证据记录的 `contains_result` 缺少新版必填的 `uses.value`，迁移时补上已有计数。未替换上游验证器、受保护文件或共享环境。新旧 405 组与 426 组来自不同实验，旧表的 215 与新表的 235 不可相减解释为算法增益。

| 工作 | 结果 |
|---|---|
| [原始域审计](evidence/native/original-audit.json) | 重放 4 个既有目标，均通过。 |
| [新域审计](evidence/native/v16-audit.json) | 新增 [压缩投影](claims/TailEnergy.lean) 和 [中间宽度区间](claims/MiddleWindow.lean)，6 个目标均为 proved。仅使用三项标准公理。 |
| [校准](evidence/native/calibration_report.md) | 3/3 是前述 6 个目标中的非空见证与两项校准。已有证明全部闭合，未启动自动 Prover。 |
| [证书](evidence/native/valid-all.json)与[错误样本](evidence/native/forged-all.json) | 两份正确计数通过，9 份伪造计数全部被拒。校验了源表指纹、两个进程的反向轮换、61,344 条计时、10,224 条配置与方法记录、各组中位数、宽度、消融和种子结果。 |
| [审阅等级](evidence/native/levels.json)与[结果记录](evidence/native/ledger.json) | 所有规格均为 draft。命题为 L1 candidate，数据为 L5 evidence。没有运行自动写稿、人工批准或封签。 |
| [冻结文件](evidence/native/lock.json) | 检查通过。 |

三次 Explorer 均通过 `loopgt run --role explorer` 启动。自定义[本地交接程序](explorer_bridge.py)把原生提示交给本次会话下的独立 Codex 代理，等新脚本、结果和答复落盘后交还 LoopGT。使用了两个代理，第一轮与第三轮由同一位研究代理处理。结论仍需人工审阅。三个运行均为受控本地复核，没有调用远程模型服务或无人值守的整篇论文流程。

## 三轮发现

1. [压缩损失的反例](evidence/explorer-1/conjectures.md) · [运行记录](evidence/explorer-1/run.json)。固定分组下，代理增益为零，删除后原列最小二乘归一化残差仍可增加 81/130。四行与每块 384 行的有理数复算一致。[推广构造](writing-brief.md)给出趋近 1 的一族损失。它不说明前置程序一定生成该分组。
2. [时间与列集分解](evidence/explorer-2/conjectures.md) · [运行记录](evidence/explorer-2/run.json)。V16 对 V8 的净增 6 组中，同列同预测贡献 5 组，异列贡献 1 组。若两轮须各省时超过 10%，净增的 3 组均在异列部分。343 组相同列集、预测及得分的边际控制也有 26 组在原标准下改变判定，更严格标准有 19 组切换。
3. [数据来源与小幅损失](evidence/explorer-3/conjectures.md) · [运行记录](evidence/explorer-3/run.json)。V15 相对 V8 下降至少 0.02 的 38 组经成本和样本门槛降为 31 组，再加入组估计降为 3 组。后一步恢复的 28 组全部属于生成数据。243 组原标注为观测的数据中，门槛已使 4 组大幅降分归零。仍有 49 组执行了组估计，相对只用门槛的得分为 13 胜、28 平、8 负，累计补回 2,653 列。跌幅阈值改成 0.01 时由 2 组降到 0 组，改成 0.005 时由 4 组降到 1 组。该消融没有独立计时。387 组沿用原始数据来源标签，后加的 39 组单列，其中 18 组在主面板、21 组为补充面板。

## 版本选择

达标要求删列，得分相对全特征下降至多 0.02 个原始单位，且两个计时进程都严格更快。全留的两组计入分母。严格列要求两轮各节省超过 10%。下表为 426 组各运行一次的时间估计之和，包含预处理、选列、拟合和预测。AUC 为 55 组，普通平衡准确率为 182 组，R² 为 168 组，另外 21 组的特殊指标见[全表](evidence/methods.csv)。

| 方法 | 达标 | 严格 | 选列 s | 总计 s | AUC | 平衡准确率 | R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| 论文版 V1 | 235 | 180 | 0.332 | 8.377 | .8476 | .8237 | .5337 |
| V6 未校正 | 247 | 189 | 0.212 | 8.190 | .8476 | .8239 | .5296 |
| V8 | 232 | 182 | 0.239 | 8.247 | .8476 | .8237 | .5320 |
| V15 | 232 | 186 | 0.260 | 7.509 | .8475 | .8216 | .5251 |
| V16 | 238 | 185 | 0.325 | 7.878 | .8475 | .8235 | .5315 |
| V6、V8 同宽边际 | 233 | 179 | 0.143 | 8.179 | .8477 | .8240 | .5326 |
| V16 同宽边际 | 240 | 195 | 0.142 | 7.612 | .8477 | .8240 | .5320 |
| 自主边际 | 233 | 183 | 0.143 | 8.242 | .8479 | .8238 | .5357 |
| V16 同宽 F | 140 | 110 | 4.194 | 11.787 | .8466 | .8251 | .5311 |
| V16 同宽随机 | 153 | 116 | 0.031 | 7.211 | .7868 | .7380 | .4578 |
| 全特征 | — | — | 0.002 | 21.172 | .8440 | .8500 | .6269 |

- 同宽对照计时前已获知 K。自主边际法独立定宽。V16 比 V8 累计快 4.48%，按数据集名称汇总为 41 快、54 慢。事后剔除 ISOLET 与 Gisette，411 组从 V8 的 3.0684 秒变为 V16 的 3.0771 秒。V16 仅有 16 组在两轮均快于其同宽边际对照，对照有 300 组在两轮均更快。
- [九轮复核](evidence/archive-check.json)比较 V8 至 V16 中 10 个共同方法，后八份归档对首份的 34,080 行关键字段一致。V8 的达标数仍在 220 至 247 间，94 组至少切换一次。原标准下 V6 对其同宽边际的达标数为 7 胜、1 平、1 负。要求两轮均省时超过 10% 时为 1 胜、8 负。各轮沿用原测试划分且方法顺序不同。
- 复算 332 份输入乘 8 个选列种子的 2,656 条记录。相同列集的 708 条没有绝对分数，逐项核对列集哈希与零差值。其余使用得分。V15 和 V16 对 V8 的大幅降分分别有 308 和 29 次，其中执行组评估的 205 次恢复里，202 次来自生成数据。固定划分换种子无法检验独立泛化。
- [价格区间](evidence/price-windows.csv)在 130 组中有 72 组非空，现价选择 23 次，半价 26 次、双价 16 次。以记录的小数作有理数，逐组在区间两端与交点等位置调用原分支，共 1,040 次符合预期。同一批数据已参与探索，权重也在训练侧试算过。
- [数值边界](evidence/limits.json)仍需在新版本发布前处理。复核目标恒为 0.1 时，直接求均值后可能残留微小误差，原生内核会错过常数响应的恢复分支。近相关列下，内核的相对平方阈值与直接最小二乘的秩判据有别，两者可能报告 0 与 0.5 的不同增益。正式 130 组不存在常数复核响应，重放的组增益最大绝对差约 1.29×10⁻¹⁴，选列决定一致。未改动产生原表的内核。

## 复现

在 `MastersThesis/history` 运行。下例使用已准备好的本地副本。脚本要求新的输出目录。对旧实验只重放选列、消融与种子复测，同一列集复用已存预测分数。计时使用原始记录。

```powershell
$run = "results/minpi-study/gt16-recheck-" + (Get-Date -Format yyyyMMdd-HHmmss)
New-Item -ItemType Directory -Path "$run/evaluation" | Out-Null
Copy-Item research/group_peer/evidence/paired.csv "$run/evaluation/"
.\thesis-python.ps1 -m research.loopgt.closing.replay tmp/gt16 --out "$run/native"
.\thesis-python.ps1 -m research.group_peer.audit --evidence "$run/evaluation"
.\thesis-python.ps1 -m research.group_peer.stability --evidence "$run/evaluation"
.\thesis-python.ps1 -m research.loopgt.closing.checks tmp/gt16/notes/sources/v16 "$run/evaluation" --out "$run/tables"
.\thesis-python.ps1 -m research.loopgt.closing.archives
.\thesis-python.ps1 -m research.loopgt.closing.limits
.\thesis-python.ps1 -m pytest -q
```

[运行器](replay.py)的 `--mode prepare` 只适用于 `history/tmp` 下全新、固定提交、LF 换行的独立 LoopGT 副本，需先准备相同的 Lake 包。Git 命令从 `MastersThesis` 运行。完成准备后可用 `--mode explore --round 1`、`2` 或 `3` 分别启动一轮，逐次指定新的 `--out`。Explorer 需要实时代理读取本次生成的提示，不能直接复用旧答复。原验证阶段只读本地证据，`archives` 和 `limits` 会刷新本目录下相应派生报告。114 份协议依赖含本机二进制文件，逐字节复算需要同一构建环境。
