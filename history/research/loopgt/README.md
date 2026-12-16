# Sampled Single-peer 的 LoopGT 复核

**2026-12-15 更新**　[新版 LoopGT、三轮 Explorer 复核和英文写作提纲](closing/README.md)。当前硕士项目使用上游 `a0c8003`，在独立目录 `history/tmp/gt16` 本地运行，入口为 [closing/replay.py](closing/replay.py)。下文保留原 405 组的历史记录。新一轮 426 组的计时和判据见 [closing/evidence/methods.csv](closing/evidence/methods.csv)。

[修订论文](../../paper/minpi-lowdim/main-loopgt.pdf) · [英文源稿](../../paper/minpi-lowdim/main-loopgt.tex) · [原实验稿](../../paper/minpi-lowdim/main.pdf)

计算使用论文原来的选择器、数据划分和双进程计时。论文修订单独保存，以便同时复核原稿及复现包的 SHA-256 清单。编译修订稿时，在 `paper/minpi-lowdim` 连续两次运行 `xelatex main-loopgt.tex`。

## 本地核验

使用上游 LoopGT 提交 `95ec5d0d4c6f9212e0e62a8c4677a6049d6a2a7a`、Lean 4.36.0 和 Mathlib `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`。本机已有依赖部署在 `C:/work/学校/A.SPBU/paper/game-loop/LoopGT`。原生审计在隔离的上游检出副本中进行；命令、记录与域包见[原生工作流](native/README.md)。[官方项目与文档](https://github.com/vectorsss/LoopGT/tree/95ec5d0d4c6f9212e0e62a8c4677a6049d6a2a7a)

| 检查对象 | 结果 |
|---|---|
| 形式化 | `audit single_peer` 对非空见证、式 (3) 的双列岭增益、式 (5) 的同伴界和固定分数下的选宽单调性均给出 `proved`。三项校准目标和一项研究命题见[原始审计输出](native/logs/audit.json)。 |
| 形式化范围 | 两个增益相关结论从充分统计量出发，要求正对角元和正 Schur 曲率。选宽命题针对非负实数分数、正参考值及非零分母。四个目标仅用三项 Lean 标准公理。论文第 3.2 节说明这些假设与样本设计之间的关系。[本地重放命令](lean/README.md) |
| 非空见证 | 初稿的抽象实例满足 Lean 假设，但无法由论文规定的标准化数据生成。修订后的见证使用四行数据、两列正交的预测变量和一个回归响应。岭惩罚为 2，两个对角元均为 6，特征与响应的内积为 4 和 0。换用该见证后，四个目标重新编译通过。[数据、复算结果与证明摘要](native/logs/retry/realizable-witness.json) |
| 原始实验 | 重新选列、拟合和预测；两轮原始计时重建 405 组主表与四个补充数据集的对照表，逐字节相同。时间数值来自原测量。还核对了 331 组消融、31 组低维子集实验以及补充数据的 12 组配置。[复核统计与输入哈希](evidence/report.json) |
| 分数与耗时 | 相对全特征，删列、两个进程都更快且得分下降至多 0.02 的有 Single-peer 215 组、穷举规则 163 组、同宽 F 131 组、同宽随机 152 组。直接与同宽随机相比，Single-peer 在 286 组得分更高，其中 9 组还在两个进程中都更快。 |
| 固定排名与选宽 | 调整相对未调整的保留列数在 315/331 组减少，16 组相同。原指标下降至少 0.02 的有 59 组，提高至少 0.02 的有 12 组。其中 115 组宽维回归分别为 35 和 4。门槛以任务原指标计，例如回归使用 R² 差值。 |
| 浮点反例 | 4 行、33 列的输入，两规则的精确有效宽度均为 3；在原 NumPy 2.4.6 实现中，调整后的商为 3.0000000000000004，保留了第四列常数列。原始 331 组消融均未出现反转。[可执行复现](evidence/width_boundary.py) · [实际输出](evidence/width_boundary.json) |

独立审读对照原文、选择器与证据核对了公式假设、固定排名的限定、抽样概率、配对计数和浮点反例。修订稿在第 2 节给出选宽不等式的证明，在结果中分别列出改变排名和改变列数造成的得分变动，在讨论中给出可复现的反例。

原生 `auto-paper` 最初因默认模型端口未监听停在 Setup Reviewer。第二次使用本机 Qwen 服务并将单槽上下文增至 65,536 tokens。通过 LoopGT 的自定义后端接口，审稿角色先读九页原始 PDF，再看域包、Lean 定义和检查器。首轮意见要求把已实现的 `min` 加入评分公式，末行却给出 `APPROVE`，因此未获采纳。实验数据和形式化证明有独立的核验记录。[首轮审稿原文](native/logs/retry/20261205T095459Z-setup_reviewer-qwen-source-review-b370/model-review.md) · [校准 3/3](native/logs/calibration.json) · [域审计 4/4](native/logs/audit.json)

复审向同一模型提供了与原 PDF 同包的第 2 节 LaTeX。模型正确读出了 $\lambda=\sqrt m$ 和有效宽度公式，但把宽面板的同伴数写成 $p-1$。它在最终意见中提出五项必改，所要求的正性条件、评分规则和非零内积条件都已写在 `Setup.lean`。其 `REVISE` 标题后还有正文，不符合原生裁决末行格式。两轮均未获得有效封签，Setup 和选宽命题仍为 `draft`。[复审原文](native/logs/retry/20261205T100522Z-setup_reviewer-qwen-source-review-3a7b/model-review.md) · [逐条核对](native/logs/retry/review-crosscheck.md) · [原生运行状态](native/logs/retry/20261205T100522Z-setup_reviewer-qwen-source-review-3a7b/run.json)

在与复审相同的 `cf835bd` 版本上，完整域审计给出四项 `proved`。独立、干净的本地检出复用已有证明，三个校准目标全部通过。[复审后域审计](native/logs/retry/after-review/audit.json) · [复审后独立校准](native/logs/retry/after-review/clean-independent-calibration-report.md) · [最终审阅等级](native/logs/retry/after-review/levels.json)
