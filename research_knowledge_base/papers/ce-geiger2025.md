# 因果抽象与机制可解释性的形式基础

文献 ID **ce-geiger2025**。Geiger 等，JMLR 26(83), 1–64，2025。深入阅读基于期刊 §§2.1–2.6、§3.1–3.4。核验日期 2026-12-09。 [期刊原文](https://www.jmlr.org/papers/volume26/23-0058/23-0058.pdf) · [arXiv 版本](https://arxiv.org/abs/2301.04709)

## 模型、定义与证明

- **问题。** 在什么含义下可读的高层算法忠实解释低层神经计算？定义需要区分同一输入输出行为与干预后的同一行为。
- **模型。** §2.1 Defs. 2, 5, 8 以签名 $\Sigma$、机制族 $\{F_X\}$ 与联立机制方程解集 $\operatorname{Solve}(M)$ 表示 deterministic causal model；无环模型解唯一，作者的定义也区分有环时的集合情形。§2.2 干预作用于机制，构成可组合的 intervention algebra，范围可以超出硬替换。
- **原文数学结论。** §2.3 的 exact transformation 以状态映射 $\tau$ 和干预映射 $\omega$ 连接模型。交换条件可写作 $\tau(\operatorname{Solve}(M_I))=\operatorname{Solve}(H_{\omega(I)})$，按定义还须满足映射和干预代数的条件。Def. 31 用低层变量分块及块值映射指定 alignment，Def. 33 定义其诱导的 constructive abstraction。
- **证明思路。** Prop. 40 将 alignment 的组合拆为 marginalization、variable merge、value merge。先丢弃底块，再按目标变量重组源变量，最后按源块值映射归并取值。这是对 alignment 分解的命题，分解本身不替代对 exact transformation 的检验。§2.4 Def. 41 另指定距离与聚合函数表达 approximate transformation；§2.5 Defs. 44–48 区分互换干预和抽样分布上的干预一致率。
- **原文例证。** §2.3.1 Example 3 用二维实值旋转表示 Boolean conjunction 的中间变量。旋转下原始坐标中的逐神经元显著性和旋转后概念坐标中的干预会不同。§§2.6–2.7 和 §3 给出构造案例或重述既有实证方法；框架本身不对一般训练 LLM 给出实证覆盖率。

## 保证、局限和可迁移性

- **保证对象。** Exact transformation 保证指定干预代数中的跨模型解集等式。一个独立的规范证明仍要说明高层模型实现题意。以某分布计算的 interchange intervention accuracy 即使很高，也只能量化已定义分布和观测下的机制一致性。
- **作者假设。** §3.1 对线性表示假说作形式化讨论，并保留需要非线性坐标变换的可能。实验中容易找到线性方向与“所有模块变量都可用线性旋转表达”之间尚有论证距离。
- **Agent 分析。** [Geiger 等 2021](https://arxiv.org/abs/2106.02997) 的自然逻辑例子给出干预对齐数据，[DAS](https://proceedings.mlr.press/v236/geiger24a.html) 将其变成连续优化搜索。[抽象解释](ce-cousot1977.md) 则通过集合包含获得安全性质。可尝试用后者检查前者候选对齐的反例，但要让输入/干预、统一量词和容许误差可对齐。
- **项目假设。** 学习一个小型残差子空间并冻结其读出；在登记过的干预集合上建立区间误差与分类裕量。如果抽象转移具有正裕量，尝试用全域界建立更强的交换性；如果出现经重放的真反例，修订高层算法或缩小其明确适用输入域。
- **待解问题。** 对齐可能非唯一，且干预产生的内部状态可能落在自然可达域之外。需明确研究目标是自然执行充分性、反事实机制的等式，还是两种保证同时成立。
