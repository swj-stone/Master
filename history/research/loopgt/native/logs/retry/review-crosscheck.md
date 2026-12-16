# 本地模型审阅的独立科学核对

本记录由 Codex 对照存档材料编写。原生 Setup Reviewer 的结论以相应运行目录中的模型原文和控制器状态为准。人工签字栏仍为空。冻结 PDF 的 SHA-256 为 `c183b6414a7d4d7de3c68f5a46ff4fba982457b0c449f2e216f455f7242cee11`。下文论文行号指向该 PDF 的配套 TeX。[冻结稿](../../../../../paper/minpi-lowdim/main.pdf) · [配套 TeX](../../../../../paper/minpi-lowdim/main.tex)

## 第一轮 · 20261205T095459Z-setup_reviewer-qwen-source-review-b370

**第一轮没有形成可用于封签的规格批准。** Qwen 在末行写下 `APPROVE`，同时在第 40 行要求补写源码中已有的定义。原生运行状态为 `failed`，退出码 1。其间的 `selftest` 和领域模块 Lake 构建均退出 0，各自证明的事项见下表。[模型原文](20261205T095459Z-setup_reviewer-qwen-source-review-b370/model-review.md) · [首次读稿笔记](20261205T095459Z-setup_reviewer-qwen-source-review-b370/source-first.md) · [原生状态](20261205T095459Z-setup_reviewer-qwen-source-review-b370/run.json) · [命令回执](20261205T095459Z-setup_reviewer-qwen-source-review-b370/commands.json)

| 项目 | 模型记录 | 独立核对 |
|---|---|---|
| 选择阶段的惩罚 | 初读第 15 行写 $\lambda=m$。终稿未给出 $\lambda$。 | 冻结稿第 50 行给出 $\lambda=\sqrt m$。第 122 行用于下游预测器的惩罚为 1。四行非空见证使用 $\sqrt4=2$。 |
| 保留宽度 | 初读第 24、38 行称 $K$ 为加权和或权重平方和。终稿未给出 $K$。 | 冻结稿第 81–90 行规定窄输入取 $w_j=s_j$，宽输入取 $w_j=s_j^2/(s_j+b)$ 并单列零分数。至少一个分数为正时，$K=\lceil(\sum_j w_j)^2/\sum_j w_j^2\rceil$。全零时保留全部列。另列的宽度定理针对固定的非负实数分数、正参考值和非零分母；已有 binary64 例子中精确结果均为 3，实际宽度由 3 变为 4。 |
| 增益与分数 | 终稿第 18–23 行正确辨认边际增益、单同伴增益、取最小值的分数和非零内积；把 Schur 曲率和残差归在式 (2)。第 40 行要求补写取最小值。 | 冻结稿第 56–62 行的式 (2) 只给出边际增益。曲率与残差来自式 (3)。`Setup.lean` 第 34 行已明确写出 `min (marginal p) ((∑ k, gain p k) / p.h)`，模型自己在第 22 行也正确引用该定义。 |
| 样本、同伴与有效性 | 终稿第 7–11 行把 $h$ 解释为玩家数，称有效性定义含 $p,m$。第 48–54 行认为行或同伴是否无放回尚未确定，并认为 Lean 已选定了两者。 | `Panel` 的两个自然数是合格同伴数 $h$ 和响应维数 $c$。域只接收非空面板的充分统计量，未实现行抽样、同伴抽样或单列回退。冻结稿第 47 行规定从每个不相交行区间抽一行，或直接使用全部行；第 65–71 行明确宽表无放回抽 8 个不同列，再排除候选列自身。正曲率来自 §2.1 的岭 Gram 矩阵。 |
| 校准与定义范围 | 初读第 31–38 行把式 (1)–(7) 都列为校准目标；终稿没有逐项核对校准声明。第 24 行把条件与论文对原始输入的约束等同。 | 域清单含 1 个非空见证及 2 个数学校准目标，分别是式 (3) 的目标函数最小值差与式 (5) 的有限面板界。第四个通过检查的目标是独立研究命题。论文的原始设计产生正曲率；一般正曲率面板未必可由其原始数据生成。例如 $h=c=1$、两对角元均为 $1/2$、内积为零满足域条件，但非空数据的岭惩罚至少为 1。修正后的非空见证本身可由四行实际输入生成。 |
| 数据与检查器 | 终稿第 30 行只列 `benchmark_counts / None`，没有说明任何计数或伪证书。 | 有效证书复算十项计数。405 组中有 403 组删列，320 组同时删列且两个计时进程都更快；其中 215 组得分损失不超过 0.02。相同综合标准下，穷举、同宽 F、同宽随机分别是 163、131、152，采样规则与随机共同达标 114。对同宽随机，286 组仅指得分更高，其中 9 组还在两个进程都更快。证书实现采用 $10^{-12}$ 得分容差。见冻结稿第 136、180、185–201、208 行及固定表复算。 |
| 验证范围与来源 | 模型称读完指定文章，来源记录正确。 | 第一轮 URL 返回 200，352883 字节，内容摘要与冻结 PDF 相同。四份分派到领域检查器的伪证书分别检验缺字段、错误类型及两种计数混淆；三项单独的输入破坏测试检验摘要、重复配置标识与宽度失配。计数与时间属于经验观测。 |

[Lean 定义](../../../lean/LoopGT/Domains/SinglePeer/Setup.lean) · [校准清单](../../domains/single_peer/domain.json) · [宽度命题](../../../lean/LoopGT/Domains/SinglePeer/Claims/WidthShrinkage.lean) · [四个目标的复编记录](realizable-witness.json) · [binary64 反例](../../../evidence/width_boundary.json) · [有效证书](checker-coverage/valid.json) · [四份伪证书](checker-coverage/forged.json) · [输入故障测试](checker-coverage/input-guards.json) · [文献访问回执](20261205T095459Z-setup_reviewer-qwen-source-review-b370/source-verification.json)

## 第二轮 · 20261205T100522Z-setup_reviewer-qwen-source-review-3a7b

**第二轮正确读出了 $\lambda$ 和 $K$；终稿给出的五项必改理由均无法由所审源码支持。** 模型在第 67 行的 Markdown 标题中写下 `REVISE`，其后还有一段正文。角色约定要求文件末行单独写出规定的裁决。原生运行退出 1，状态为 `failed`。[模型原文](20261205T100522Z-setup_reviewer-qwen-source-review-3a7b/model-review.md) · [运行记录](20261205T100522Z-setup_reviewer-qwen-source-review-3a7b/run.json)

### 第二轮首次读稿

这轮增加了冻结稿 §2 第 46–96 行的逐字 TeX。初读笔记第 14 行正确给出 $\lambda=\sqrt m$，第 80 行正确抄出 $K=\lceil(\sum_j w_j)^2/\sum_j w_j^2\rceil$。这修正了第一轮的两个具体错误，尽管第 23 行仍笼统地把 $K$ 称作「加权和」。第 15、19、33 行也正确写出分层抽行和宽表无放回共抽 8 列。第 34 行却普遍写 $h_j=p-1$。该等式只在 $2\le p\le32$ 的全同伴分支成立；宽表中若 $j\in H$ 则 $h_j=7$，若 $j\notin H$ 则 $h_j=8$，而 $p=1$ 另取边际增益。第 54–92 行把若干定义和预处理列为校准目标，遗漏真正的非空声明与式 (5) 的界。笔记第 92 行截在未写完的条件，服务记录状态为 `completed`，输出 1600 个 token，恰好等于请求上限。[首次读稿笔记](20261205T100522Z-setup_reviewer-qwen-source-review-3a7b/source-first.md) · [输入出处](20261205T100522Z-setup_reviewer-qwen-source-review-3a7b/source-formula-provenance.json) · [生成记录](20261205T100522Z-setup_reviewer-qwen-source-review-3a7b/source-first-metadata.json)

### 第二轮最终审阅

| 模型原文 | 对照结果 |
|---|---|
| 第 16–23 行的数学对应 | 边际增益对应式 (2)，Schur 曲率、残差和单同伴增益对应式 (3)，分数对应式 (4)。这些对应正确。式 (5) 用到非零内积同伴集合的基数；Lean 中 `correlated` 返回集合，`Stmt_peerBound` 才取基数。维数 $h,c$ 分别是同伴数和响应维数。|
| 第 7–10 行的退化实例 | 论文允许常数列并将它标准化为零。取 $m=4$、候选列全零，另有一个标准化非恒定同伴，则两对角元为 2、6，交叉内积为零，候选 Schur 曲率为 2，满足 `family.valid`。将常数列列为已排除属于实错。Lean 的 `h>0` 适用于式 (4) 的非空同伴面板；原文允许单列回退。域中没有“玩家”字段。|
| 第 39–46 行的必改项 1–3 | `Setup.lean` 第 41 行已经逐项要求 $h>0,c>0$、候选与每个同伴的对角项严格为正、每个同伴的 Schur 曲率严格为正。模型自己在第 23 行完整列出了它们。三项“完成条件”都已满足。|
| 第 48–52 行的必改项 4–5 | `Setup.lean` 第 34 行已给出边际增益与条件增益均值的最小值，第 36–37 行的集合筛选已指定交叉内积不等于零。这两个定义均在 `Setup.lean`。在 `Statements.lean` 重复定义或注释对解决所称缺失没有数学作用。|
| 第 56、61、65 行的采样与计算判断 | 冻结稿第 65–71 行规定从所有列中随机无放回抽一个 8 列面板，一旦抽好全部候选共用。先随机抽取和随后固定共用可以同时成立。第 55 行定义 $A=Z^\top Z+\lambda I,\ B=Z^\top Y$，充分统计量的数学计算已指定；Lean 将其作为输入。关于凹性，论文用的是固定边际增益 $a$ 时的一元函数 $t\mapsto\min(a,t)$。建议若延伸到对整个输入矩阵的凹性，就超出该论证。|
| 第 29 行的检查器与最终覆盖 | 正文再次写 `benchmark_counts / None`，未列四份实际被拒的领域伪证书、固定表的输入测试或十项复算值，也未核对三个 Setup 目标与独立宽度命题的区别。第 35 行的来源标题可与冻结稿核对。初读中已经纠正的惩罚和宽度公式，在终稿中均未再核对。|

两轮均未建立从任意原始设计到 Lean 面板的形式化对应，也未核证采样概率或下游预测质量。现有复编确立了四个声明在各自假设下成立，固定表验证确立了上述十个计数。第二轮的五项必改要求不构成改动这些声明或论文公式的依据。[源码定义](../../../lean/LoopGT/Domains/SinglePeer/Setup.lean) · [校准声明](../../../lean/LoopGT/Domains/SinglePeer/Statements.lean) · [复编输出](realizable-witness.json) · [复算输出](checker-coverage/valid.json) · [伪证书核验](checker-coverage/forged.json)
