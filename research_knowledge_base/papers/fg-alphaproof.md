# AlphaProof

- ID `fg-alphaproof`
- [Nature 原文](https://www.nature.com/articles/s41586-025-09833-y)；DOI 10.1038/s41586-025-09833-y，2025-11-12 在线发布，后收入 Nature 651（2026），607–613。
- 2026-12-09 查阅正文、Methods、Figs. 1–2 和 Extended Data Figs. 7–9 对应说明；本文未重新运行训练、搜索和形式工件。

## 问题、假设与形式模型

给定有明确形式陈述且有可用数学库的数学问题，能否以定理证明内核的正确反馈训练搜索策略？正文 The Lean RL environment 与 Fig. 1 定义状态 \(s_t\) 为当前假设及目标组成的 Lean tactic state，动作 \(a_t\) 是候选 Lean tactic，反馈包含 tactic 的合法性和是否形成完整证明。训练和树搜索均依赖该外部形式环境的反馈。Methods 的 Prover agent 以 3B encoder–decoder Transformer 编码 tactic state，并给出策略与价值分布。标准 search 的选择规则用 PUCT 形式
\[
Q(s,a) + c(s) \pi^{1/\tau}(a\mid s)\,
\frac{\sqrt{\sum_b N(s,b)}}{1+N(s,a)}.
\]
这是原文 Methods 的搜索启发式，非任务正确性性质。AND 分解要求全部独立子目标解决，OR 分支尝试不同 tactic；progressive sampling 扩展值得搜索的开放动作集。Test-time reinforcement learning（TTRL）通过与目标相关的合成题变体在推理时重复训练再搜索。

## 原文可查证明与保证

Methods 的 The Lean RL environment / Interfacing with Lean 说明，搜索可对局部独立子目标使用内部占位机制，最终 closed proof term 由 Lean kernel 核验。局部 tactic 接受、训练超时和最终证明有效应分别记账。IMO 2024 的证明示例由 Extended Data Figs. 7–9 定位，正式验收由该内核验证并按竞赛标准给专家判断。严格保证针对具体的 Lean 陈述、内核与数学库，而非价值头估计是否正确或算法总能找到证明。

## 原文实验

正文 Evaluation 的 formal-imo 覆盖 258 道专家形式化的非几何历届题。miniF2F 的 test/valid 使用内部修正陈述，包括原题被误形式化为可反驳命题或有矛盾前提的情况。2024 年 IMO 的 AlphaProof 部分解决五道非几何题中的三题（P1、P2、P6），几何 P4 由 AlphaGeometry 2 处理。Methods 的 Verification and judging 记载这三项由 Lean 内核和竞赛评委双重检查。训练/测试区分使用相似项过滤；结果仍应以固定的 benchmark、库版本、搜索预算和形式化流程理解。

## 作者解释、局限与可迁移方案

作者报告难题从大规模、问题特定的 TTRL 获益。枚举候选答案、纠正形式化与完成 proof term 各有成本，部分精品题的人工 formalization 不容易，几何受当时 Mathlib 支持限制。研究记录没有证明模型内部表示等价于其逻辑状态。可借鉴的是使用同一可执行的离散转移检测候选策略，分别记录合法 tactic 率、可验证证明成功率和成本。可设一个具有有限状态的命题逻辑小任务，训练模型提出下一断言，比较直接策略、带外部反馈的 AlphaProof 式搜索、带内部离散状态声明和组合证明的模型。模型内部抽象是否足以减少搜索成本仍是待验证假设。参见 [后续 Nexus](fg-nexus.md) 与 [规格等价研究](fg-semanteq.md)。
