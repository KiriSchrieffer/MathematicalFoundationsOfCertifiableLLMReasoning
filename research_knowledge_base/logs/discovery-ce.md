# 神经计算抽象与形式验证的检索与取舍

检索及核验日期 2026-12-09（UTC−08）。理论基础不限年，最近三年从 2023-12-09 起，最近十二个月从 2025-12-09 起，最近九十天从 2026-09-10 起。使用联网搜索，候选以公开作者稿、机构库、官方会议/期刊或仓库核对。

| 范围 | 实际查询或入口 | 筛选证据 |
| --- | --- | --- |
| 理论基础 | “Cousot Cousot 1977 Abstract Interpretation unified lattice model”；“Model Checking and Abstraction Clarke Grumberg Long”；“discrete abstractions hybrid systems”；“Approximation Metrics for Discrete and Continuous Systems”；“Feedback Refinement Relations” | NYU/CMU/Technion/Pappas 作者索引；POPL/IEEE 版本；arXiv 版本记录 |
| 因果抽象 | “Geiger Causal Abstractions of Neural Networks”；“Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations”；“causal abstraction transformer arxiv after:2026-09-09” | JMLR、NeurIPS、PMLR；Geiger 从 2021 对齐实验、2024 DAS 到 2025 框架和 2026 修订的研究轨迹 |
| E 基础与障碍 | “Reluplex Katz”；“Neural network verification abstract interpretation AI2 DeepPoly CROWN”；“reachability NP complete simplest neural networks”；“neural network verification branch-and-bound general nonlinearities” | arXiv 及 ETH SRI；比较线性/非线性、上包络/完整求解和复杂度假设 |
| 2025–2026 | “precise Transformer verification PLDI”；“Transformer formal verification 2025 2026 arxiv”；“A one-layer decoder-only Transformer is a two-layer RNN”；“BEAVER deterministic LLM verifier” | PLDI DeepT 至 CAV 2026 精化；CAV 接收以 arXiv 备注为依据；BEAVER 核对 2026-11 v3 App. D |
| 近九十天 | “formal verification transformers neural attention arxiv after:2026-09-09 before:2026-12-10”；“transformer provably correct mechanistic interpretation verification” | IRN gap 09-14、多头表示 10-18、锥认证 10-31，aiXiv Max-of-K 11-15；加权自动机的 10-03 arXiv 上载须与 07-02 首次公开章节区分 |
| 引文与跨领域 | AI² References [7] → Cousot 1977；Liu 2026 §6 Ref. [3] → DeepT；aiXiv Refs. [9], [16], [24] → Gross、Ladner、Wu；Wu §1 → Gross；Springer 加权自动机文献 → ARC-Tran | 从已知原始工作延伸到正式发表/后续论文，再核对后续论文的参考表。保留引用与分析关系的证据边界 |

## 排除、版本与质量

- 不纳入媒体、一般介绍和仅有黑箱性能测量且无实质相关机理的候选。所用公开来源覆盖 arXiv、Springer、JMLR、NeurIPS、PMLR、ETH 等，无访问控制绕行。
- arXiv:2108.13179 与其期刊扩展 arXiv:2203.07941 共用 ce-saelzer2023，早版附在记录中。ce-geiger2025 的 2023/2024 arXiv 与 JMLR 版本共用主条目。BEAVER 保留 2025 初版和 2026-11-24 v3。Springer 官方章节首次在线日优先于整本书的出版日。
- 深读代表原文关键公式、定理和边界已提取；定向核查代表访问相关正文；摘要级条目仅按摘要提取。未运行各作者的实现；公开工件可核验程度与自行复现状态分开。记录使用来源链接和版权元数据，未复制原文。
- aiXiv ce-fable2026 明确标识为 AI 署名的预印本；作者报告已机器核验并提供仓库，独立构建尚待测试。Somani、Ataei 和 Ladner 的研究同样保留预印本状态和适用条件。
