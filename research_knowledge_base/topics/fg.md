# F、G 可核查推理与产业证据

[综述里的机构矩阵](../reviews/industry-frontier.md) · [检索记录](../logs/discovery-fg.md) · [结构化条目](../database/fg.jsonl) · [关系索引](../database/relations-fg.jsonl)

## 从表达真值到证明任务含义

研究一项模型输出时，先写明形式目标 `T` 及公理，再检查证书 `π : T`。还需有从任务陈述到 `T` 的 fidelity 证据。形式陈述已知真、推导依赖已知前件、自然语言意图被保留是不同性质。阅读顺序建议从 [Lean 4](https://link.springer.com/chapter/10.1007/978-3-030-79876-5_37) 与 [ProofNetVerif](https://aclanthology.org/2025.emnlp-main.907/) 到 [SemantEq](../papers/fg-semanteq.md)，再用 [VerifyThisBench](https://www.microsoft.com/en-us/research/publication/verifythisbench-joint-evaluation-of-code-specifications-and-proofs/) 的规格错误做负对照。

## 从草稿到可检查证书

[Proof-Carrying Code](https://doi.org/10.1145/263699.263712) 提供分离候选生成者和可信验证者的范式。[LeanDojo](https://leandojo.org/) 提供可记录的 proof state、tactic 和依赖。[AlphaProof](https://www.nature.com/articles/s41586-025-09833-y) 借助已形式化任务与内核反馈训练模型，[Hilbert](https://arxiv.org/abs/2509.22819) 将计划和递归子目标拆分，[Nexus](../papers/fg-nexus.md) 将多种策略扩展至选取的开放数学题。可记录每条 trajectory 的 theorem hash、库版本、是否含未授权公理、验证耗时和反例；证书的可信基础含 proof assistant 的内核和声明。

## 从连续神经计算到离散逻辑

[IBM 电路构造](https://research.ibm.com/publications/specifying-exact-circuit-algorithms-in-universal-transformers) 提供在架构和参数明确的情况下实现布尔电路及模算术的正对照。[MetaPCR-LLM](../papers/fg-metapcr.md) 对应另一条路线，证书验证发生在已经显式编码的逻辑图，各跨域转换有独立义务。训练后 Transformer 需要额外证明内部状态与所指定的离散节点及作用一致。可尝试三组对照，分别使用手工构造权重、训练后电路、同模型配外部校验器。

## 执行来源与可复现测试床

[FlashProve](../industry/fg-flashprove.md)、[DeepProve](https://eprint.iacr.org/2026/1112) 和 [zkLLM](https://arxiv.org/abs/2404.16109) 给出不同规模、近似算术与证明开销的模型执行参照。对列入验收检查的每个性质，记录算术精度、量化、位置/前缀以及 trusted implementation。[Olmicro](https://allenai.org/papers/olmicro) 可提供训练阶段及规模对照，[GSM-Symbolic](https://arxiv.org/abs/2410.05229) 可提供同数学规则、不同表述的反例，再测固定输入域上的行为保证。
