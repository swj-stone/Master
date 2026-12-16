# Sampled Single-peer 论文与实验

当前英文稿只采用 **Single-peer 自适应选宽**。进入 [论文 PDF](paper/minpi-lowdim/final/main.pdf) · [LaTeX 源稿](paper/minpi-lowdim/final/main.tex) · [逐组结果](paper/minpi-lowdim/final/results.csv) · [算法与复现](research/final_check/README.md)。正文分别报告 426 组开发配置和 24 组额外验证。

[收尾结论与核查记录](paper/minpi-lowdim/revisions/2026-12-16-closeout.md) · [论文源文件包](paper/minpi-lowdim/final/single-peer-manuscript.zip) · [含算法和证明的离线复现包](paper/minpi-lowdim/single-peer-replication.zip)

## 历史实验与稿件

原始论文版记为 **Single-peer V1**。原始结果表用 `fast` 表示 V1，用 `single` 表示穷举单同伴的对照。V2 至 V16 在独立目录中实现和评测，沿用 V1 的基准数据。

| 内容 | 入口 |
| --- | --- |
| Single-peer V1 | [论文版入口 `select_fast`](research/fast_single/selector.py) · [C 计算内核](research/fast_single/panel_votes.c) |
| Single-peer V2 | [算法与复现](research/selective_peer/README.md) · [选列入口](research/selective_peer/selector.py) · [426 组配对结果](research/selective_peer/evidence/summary.md) |
| Single-peer V3 | [自适应选宽与剪枝](research/bounded_peer/README.md) · [选列入口](research/bounded_peer/selector.py) · [426 组配对结果](research/bounded_peer/evidence/summary.md) |
| Single-peer V4 | [合并扫描与同宽重排](research/fused_peer/README.md) · [426 组配对结果](research/fused_peer/evidence/summary.md) · [共享噪声检验](research/fused_peer/evidence/mechanism.md) |
| Single-peer V5 | [固定列数检索互补同伴](research/adaptive_peer/README.md) · [426 组配对结果](research/adaptive_peer/evidence/summary.md) · [共享噪声检验](research/adaptive_peer/evidence/mechanism.md) · [穷举换列诊断](research/adaptive_peer/evidence/diagnostic.md) |
| Single-peer V6 | [同伴残差投票](research/residual_peer/README.md) · [426 组配对结果](research/residual_peer/evidence/summary.md) · [冗余与噪声检验](research/residual_peer/evidence/mechanism.md) · [选列种子敏感性](research/residual_peer/evidence/stability.md) |
| Single-peer V7 | [逐列更新条件增益](research/innovation_peer/README.md) · [426 组配对结果](research/innovation_peer/evidence/summary.md) · [逐次换列复核](research/innovation_peer/evidence/audit.md) · [多源检验](research/innovation_peer/evidence/mechanism.md) · [选列种子敏感性](research/innovation_peer/evidence/stability.md) |
| Single-peer V8 | [双向复核换列](research/crossfit_peer/README.md) · [426 组配对结果](research/crossfit_peer/evidence/summary.md) · [换列数量对照](research/crossfit_peer/evidence/audit.md) · [弱信号检验](research/crossfit_peer/evidence/mechanism.md) · [高维检验](research/crossfit_peer/evidence/wide.md) · [选列种子敏感性](research/crossfit_peer/evidence/stability.md) |
| Single-peer V9 | [合成同伴与换列最优性](research/consensus_peer/README.md) · [426 组配对结果](research/consensus_peer/evidence/summary.md) · [方法排序](research/consensus_peer/evidence/ranking.md) · [同数量换列对照](research/consensus_peer/evidence/audit.md) · [高维检验](research/consensus_peer/evidence/stress.md) · [选列种子敏感性](research/consensus_peer/evidence/stability.md) |
| Single-peer V10 | [合成同伴与逐次条件更新](research/guarded_peer/README.md) · [426 组配对实验](research/guarded_peer/evidence/summary.md) · [方法排名](research/guarded_peer/evidence/ranking.md) · [选列成本](research/guarded_peer/evidence/sensitivity.md) · [换列复查](research/guarded_peer/evidence/audit.md) · [合成检验](research/guarded_peer/evidence/stress.md) · [种子复测](research/guarded_peer/evidence/stability.md) |
| Single-peer V11 | [特征可替代性与局部换列](research/substitute_peer/README.md) · [426 组配对实验](research/substitute_peer/evidence/summary.md) · [方法排名](research/substitute_peer/evidence/ranking.md) · [独立复算](research/substitute_peer/evidence/audit.md) · [选列计时](research/substitute_peer/evidence/selection.md) · [合成检验](research/substitute_peer/evidence/stress.md) · [种子复测](research/substitute_peer/evidence/stability.md) |
| Single-peer V12 | [按同伴可替代性换列](research/vote_peer/README.md) · [426 组配对实验](research/vote_peer/evidence/summary.md) · [独立复算](research/vote_peer/evidence/audit.md) · [相近测量的差值](research/vote_peer/evidence/near_pairs.md) · [合成检验](research/vote_peer/evidence/stress.md) · [种子复测](research/vote_peer/evidence/stability.md) |
| Single-peer V13 | [留一复核和高维搜索](research/press_peer/README.md) · [426 组对照](research/press_peer/evidence/summary.md) · [复算与消融](research/press_peer/evidence/audit.md) · [高维测试](research/press_peer/evidence/wide_test.md) · [合成检验](research/press_peer/evidence/stress.md) · [种子复测](research/press_peer/evidence/stability.md) |
| Single-peer V14 | [联合换列与剪枝](research/joint_peer/README.md) · [426 组对照](research/joint_peer/evidence/summary.md) · [联合目标复算](research/joint_peer/evidence/audit.md) · [高维重复列](research/joint_peer/evidence/wide_test.md) · [选列计时](research/joint_peer/evidence/selection.md) · [种子复测](research/joint_peer/evidence/stability.md) |
| Single-peer V15 | [自适应换列和缩宽](research/triage_peer/README.md) · [426 组对照](research/triage_peer/evidence/summary.md) · [复算与消融](research/triage_peer/evidence/audit.md) · [高维测试](research/triage_peer/evidence/wide_test.md) · [选列计时](research/triage_peer/evidence/selection.md) · [种子复测](research/triage_peer/evidence/stability.md) |
| Single-peer V16 | [整组删除评估](research/group_peer/README.md) · [426 组对照](research/group_peer/evidence/summary.md) · [复算与消融](research/group_peer/evidence/audit.md) · [高维与联合信号](research/group_peer/evidence/wide_test.md) · [选列计时](research/group_peer/evidence/selection.md) · [种子复测](research/group_peer/evidence/stability.md) |
| 对照方法与实验 | [穷举 Single-peer](research/peer_crossover/single.py) · [含同宽 F、同宽随机和全特征的配对实验](research/fast_single/runner.py) |
| 源稿、三张图与实验结果 | [论文 PDF](paper/minpi-lowdim/main.pdf) · [图表与来源](paper/minpi-lowdim/README.md) · [405 组逐项结果](research/fast_single/evidence-extension/all-405.csv) |
| LoopGT 复核与修订稿 | [修订论文](paper/minpi-lowdim/main-loopgt.pdf) · [本地 Lean 证明、实验重放与浮点反例](research/loopgt/README.md) |
| 同伴机制与选宽验证 | [独立边际对照、Greedy RLS、候选版和新数据验证](research/peer_validation/README.md) · [逐配置配对结果](research/peer_validation/evidence/paired.csv) |
| 复现 | [环境和运行命令](research/single_reproduction/README.md) · [逐文件 SHA-256 清单](research/single_reproduction/keep.csv) · [完整复现包](packages/single-peer-paper-56f47fa.zip) |

从本目录运行以下命令。第一条执行 V1 至 V16 和边际对照的测试，第二条校验 V1 原始 ZIP 及校验值，第三条用原始两轮计时重建论文结果表。修订稿的说明文件已更新，直接对当前目录运行旧版 `bundle verify` 会报告该文件与原清单不同。

```powershell
.\thesis-python.ps1 -m pytest -q
.\thesis-python.ps1 -m research.single_reproduction.bundle verify-zip
.\thesis-python.ps1 -m research.single_reproduction.replay archived
```

`experiments/`、`src/` 和 `research/` 中还保留了正式实验实际调用的数据、模型和对照模块。文本面板依赖 `tmp/text-peer-panels-20261118b/` 中的矩阵，信用卡实验依赖与 `history/` 同级的 `data/` 和 `results/`。

本次从工作目录移出的旧源码、测试和实验资料存于硕士工作树的本地归档，详见[逐文件恢复说明](../packages/history-cleanup-56f47fa/README.md)。
