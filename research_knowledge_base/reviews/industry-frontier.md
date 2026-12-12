# 工业前沿综述

证据截点为 2026-12-09（UTC−08:00）。下表使用原论文、官方报告及作者工件。形式结果以所声明的验证关系为范围；行业内部复跑和独立重现是不同证据。复查检索见 [G 检索日志](../logs/discovery-fg.md)，条目 ID 可在 [FG 数据](../database/fg.jsonl) 搜索。

| 机构 | 核验成果与证据 | 保证范围和待查处 |
| --- | --- | --- |
| OpenAI | `fg-curriculum` 的形式数学课程以 Lean 反馈训练；`fg-openai-ten` 记录 2026-08-01 多项研究的人工整理与形式化。10–11 月的学界共享说明继续提供工件，并指出社区解释仍需时间。 [ICLR 论文](https://arxiv.org/abs/2202.01344) [八月发布](https://openai.com/index/ten-advances-in-mathematics/) [学界合作说明](https://openai.com/index/building-scientific-understanding-with-academic-communities/) | 对具体命题逐份检查 artifact、定理形式化及依赖。结果发布不提供模型运行轨迹的正规化证据。 |
| Anthropic | `fg-flashprove`（2026-11-02）的 Lean 协议形式化和 GPU/C++ 实现有不同证据；2026-09-04 的 Fermat 项目是已知数学结果的 Lean formalization；机制论文及实验追踪数学计算的候选路径。 [FlashProve](../industry/fg-flashprove.md) [Fermat](https://www.anthropic.com/research/formalizing-fermats-last-theorem) [追踪 Claude](https://www.anthropic.com/research/tracing-thoughts-language-model) | FlashProve 认证承诺模型的特定执行，Fermat 工件认证指定数学命题，机制追踪给经验干预证据。将三者分别复查。 |
| Google DeepMind | `fg-alphaproof` 以 Lean 及专家 formalization 验收竞赛证明；`fg-nexus` 报告开放数学题的证书，并在 2026-11-19 进入独立 Research Highlight。AlphaProof Code 于 11-10 发布，提供经专家审查的 Lean 规格和编译程序满足规格的案例。 [AlphaProof](https://www.nature.com/articles/s41586-025-09833-y) [Nexus](../papers/fg-nexus.md) [AlphaProof Code](https://deepmind.google/blog/introducing-alphaproof-code/) | 外部 proof assistant 各自核验数学定理或程序的指定性质。批准规格、体系结构模型和求解预算需要固定。 |
| Microsoft Research | `fg-lean4` 支撑证书核验；`fg-verifythis`（NeurIPS 2026）实证测量规格、实现、证明和任务意图。Microsoft 的 Euclean 聚焦形式化几何中的隐含假设。 [Lean](https://www.microsoft.com/en-us/research/project/lean/) [VerifyThisBench](https://www.microsoft.com/en-us/research/publication/verifythisbench-joint-evaluation-of-code-specifications-and-proofs/) [Euclean](https://www.microsoft.com/en-us/research/publication/euclean-automated-geometry-problem-formalization-with-unified-verification-in-lean-2/) | 与生成规格一致的形式证明未必覆盖人类本意。可迁移的是独立验收协议及诊断数据。 |
| Meta AI / FAIR | `fg-htps` 使用 proof hypergraph；`fg-autoformbot` 以 Lean 和依赖图正式化书籍；`fg-autobench`（10 月官方发布）以专家审定的 341 个 Lean 陈述测试高级数学 formalization。 [HTPS](https://arxiv.org/abs/2205.11491) [Atlas](https://ai.meta.com/research/publications/autoformbot-formalizing-mathematics-at-scale/) [AutoformBench](https://github.com/facebookresearch/autoformbench) | 库依赖和陈述审核制约复杂正式化的成功率。证明验收依赖 Lean，与内部激活解释分立。 |
| Apple Machine Learning Research | `fg-gsm-symbolic` 的题型重实例化给经验负例；`fg-hilbert`（2026-03-16 v2）用专门证明器、递归子目标和可信 Lean 反馈提升特定基准求解。 [GSM-Symbolic](https://machinelearning.apple.com/research/gsm-symbolic) [Hilbert](https://machinelearning.apple.com/research/hilbert) | 两类工作可配合区分题面鲁棒性和已证明的形式目标。此次限定窗口未核实 90 天内的新内部认证研究。 |
| NVIDIA Research | `fg-leandojo` 的开放轨迹、检索与验证有 NVIDIA 作者；`fg-nemotron`（2026-06）技术报告描述混合架构、证明数据与推理评估。 [LeanDojo](https://leandojo.org/) [Nemotron 3 Ultra 报告，p. 26](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf#page=26) | 可复用训练/基准设置和轨迹，训练中用 verifier 仍需要部署时的独立保证。本窗口内直接的模型内部数学证书未核实。 |
| IBM Research | `fg-ibm-circuit`（2025-12-02）作者给出修改的 universal transformer 与明确指定参数的模算术和布尔电路例；`fg-ibm-arlc` 比较数值范围扩大时的 LLM 与 neuro-symbolic 基线。 [电路论文](https://research.ibm.com/publications/specifying-exact-circuit-algorithms-in-universal-transformers) [ARLC](https://arxiv.org/abs/2412.05586) | 电路存在性是内部算法保证的强对照，权重来自构造。在训练后模型中发现并复证同种不变量是额外课题。90 天限定检索未核实同类新增结果。 |
| Allen Institute for AI | `fg-olmicro`（2026-11-30）公开可追踪训练阶段的 275M–2.7B 混合模型；OMEGA 测试可控数学泛化。 [Olmicro 技术报告](https://allenai.org/papers/olmicro) [OMEGA](https://allenai.org/blog/omega) | 模型、检查点、代码和配方增加可复现性；文中经验准确率属于待解释现象。混合模型用于机制研究时需架构对照。 |
| 其他团队 | `fg-semanteq`（2026-10-23）定义对库和允许改写敏感的形式等价；`fg-metapcr`（2026-11-10）组合异构逻辑证书；`fg-deep-prove` 的 2026 CCS 版本比较完整生成执行证据。 [SemantEq](../papers/fg-semanteq.md) [MetaPCR](../papers/fg-metapcr.md) [DeepProve](https://doi.org/10.1145/3830454.3832622) | 将已形式化陈述的等价、异构验证对象的组合、可验证执行分开记录与比较。 |

## 能迁移的设计与尚待验证的连接

- **绑定具体对象。** 认证记录可包含权重或版本、输入条件、参考模型、受信内核、算术环境及陈述哈希。FlashProve 和 Lean 证明系统给出两种绑定对象。分开验收可避免把强密码学或强工具校验混同为数学任务的正确性。
- **构造正例和负例。** IBM 的电路是有明确离散语义的正对照。Apple GSM-Symbolic 的细粒度题面替换、Microsoft VerifyThisBench 的意图错配和 MetaPCR 的桥消融提供三种可复现错误模式。
- **建立可信抽象接口。** 可以尝试先验证内部神经步骤到离散步骤的 simulation，再复用 Lean/SMT 或 SemantEq 校验孤立步骤及结果。在本轮索引中，没有实践证据足以确定该组合适用于任意商业 LLM 的自由形式推理；可得结论限定到所核查材料。
