# 15 篇核心文献与阅读顺序

每一组先读前置定义，用组末的交付检验理解。原文及冻结版本由[来源索引](../sources/index.md)按 ID 查找。深读笔记与课程选文不必完全相同。

| 顺序 | 阶段与文献 | 前置概念和重点位置 | 精读理由、目标与下一步 |
| --- | --- | --- | --- |
| 1 | 数学基础 · Cousot & Cousot [@ce-cousot1977] | 偏序、完全格、单调不动点。读语义近似、抽象格与对应转换。 | 推导 sound transformer 如何由具体语义诱导，为可达性和抽象状态验证定义量词。 |
| 2 | 数学基础 · Halko 等 [@d-halko2009] | SVD、算子范数、Gaussian 小球界。读 §4.1–4.2、Lemma 4.1。 | 分开构造和独立后验验证，准备低秩残差的统计与数值方案。 |
| 3 | 数学基础 · Chaturantabut & Sorensen [@d-deim2010] | 投影、条件数、POD。读 DEIM 的插值算法、误差引理和非线性算例。 | 解释为何插值成本和总体误差分别受算子结构与稳定性控制，接到层误差传播。 |
| 4 | Transformer 数学结构 · Merrill & Sabharwal [@ab-merrill2023] | 电路复杂度、uniformity、有限精度。读模型和主要电路模拟定理。 | 写下定理适用的精度和架构假设，约束任何可表达性外推。 |
| 5 | Transformer 数学结构 · Castin 等 [@ab-castin2024] | Jacobian、operator norm、输入球。对照 Lipschitz 定理的上下界、长度与范数。 | 找到可传播误差的小域和不可能用全局常数证明的情形。 |
| 6 | Transformer 数学结构 · Alman & Song [@d-alman2023] | 多项式逼近、SETH。读 §1.1、§3 Theorem 3.8、§4 Theorem 4.6。 | 学会在一个数值问题中对齐近似精度和计算模型，设定 D/E 的复杂度对照。 |
| 7 | 神经网络内部算法及机制 · Nanda 等 [@ab-nanda2023] | 模运算、离散 Fourier、消融实验。读 Reverse Engineering 与训练过程。 | 把“拟合很好”变为可描述的候选算法，继续找干预和全域证明所需的变量。 |
| 8 | 神经网络内部算法及机制 · Lindner 等 [@ab-lindner2023] | RASP、attention 和残差流。读编译、人工程序到权重和用途。 | 构造带内部真值的正对照，区分手设结构、训练产生的模式和可证明的功能。 |
| 9 | 神经计算数学抽象 · Geiger 等 [@ce-geiger2025] | structural causal models、intervention、simulation。读 causal abstraction 定义与不同干预设置。 | 形式化交换条件与干预权限，写一个同输不同内部机制的反例。 |
| 10 | 严格数学认证 · Gross 等 [@ce-gross2024] | 有限域、argmax margin、机制分解。读 Max-of-K 实验设计与证明策略部分。 | 复核近似解释如何转为真实模型的行为下界，为项目 E2 建立最近基线。 |
| 11 | 严格数学认证 · Wu 等 [@ce-wu2025] | finite groups、等变性、误差分解。读 bi-equivariant 近似和验证实验。 | 比较利用任务对称性和不利用时的覆盖和成本，直接对照 E1。 |
| 12 | 严格数学认证 · Somani 等 [@ce-somani2026] | SMT/solver、冻结模型、有限 prompt 域。读校准导出、局部义务、范围控制。 | 把透明 circuit 变成可检查产物，列出外推到其他提示或未修改模型所缺的前提。 |
| 13 | 当前研究前沿 · Yang 等 [@ab-yang2026] | 可计算性、模型编码、长度外推。读模型设定和长度界障碍。 | 测试把有限域研究结论扩大到任意长度的理论代价，明确归纳策略的模型类。 |
| 14 | 当前研究前沿 · Liu & Qu [@d-liu2026] | 矩阵查询、Gaussian 验证、minimax。读 §3–§4，特别是 Theorem 4.1 和独立性。 | 为多秩路径实验预算探针并避免验证数据泄漏，理解查询成本的限制。 |
| 15 | 当前研究前沿 · SemantEq [@fg-semanteq] | 形式命题、语义等价、自动形式化。读等价检查定义、比较协议和失败分析。 | 给第三层规范桥建立审计清单，定义什么时候严格结果仍不足以回答自然语言意图。 |

组末里程碑依次为一份投影误差证据账本、一个写清量词的 Transformer 形式模型、一个机制正反对照、一个 commuting diagram、一个独立 checker 的有限输入证书，以及一份近年新结果对既有假设的冲击报告。
