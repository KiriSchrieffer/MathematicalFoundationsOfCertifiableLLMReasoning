# 连续神经计算的抽象与形式验证

## C：从连续状态到数学或符号语义

| 层级 | 要回答的问题 | 起点 |
| --- | --- | --- |
| 保守语义 | 每个真实状态及后继是否落入抽象包络？ | [Cousot & Cousot](../papers/ce-cousot1977.md)、ce-clarke1994、ce-alur2000 |
| 观察/行为关系 | simulation 与 bisimulation 保留哪类性质？ | ce-girard2007、ce-reissig2017 |
| 因果变量和干预 | 状态映射和干预约定是否让结果的交换图成立？ | [Geiger 等](../papers/ce-geiger2025.md)、ce-geiger2021、ce-geiger2024das |
| 程序和已学机制 | 从结构近似推出哪些具体资源约束和任务定理？ | [Gross 等](../papers/ce-gross2024.md)、[Wu 等](../papers/ce-wu2025.md)、[Somani](../papers/ce-somani2026.md) |
| 离散过程与分布 | 如何刻画递归推理或生成分布的状态机器？ | ce-zhang2024arc、ce-agarwal2026 |

给实际转移 $F$、规范转移 $G$、状态读出 $h$，可以研究 $h(F(x))=G(h(x))$。定义域与不变量、读出失效情况、分支解码行为和允许干预应一起登记。若选择上近似集合域，先明确保留的安全性质和映射方向；若选择双模拟或精确因果变换，需额外检查反方向匹配或干预后的解集。 [抽象解释](../papers/ce-cousot1977.md) · [因果抽象](../papers/ce-geiger2025.md)

## E：证明手段和保证对象

| 路线 | 作用范围 | 相邻文献 ID |
| --- | --- | --- |
| SMT／分支限界 | 有理分段线性计算与指定输入输出谓词；一般非线性需要相应松弛和搜索 | ce-katz2017、ce-ehlers2017、ce-wang2021beta、ce-genbab2025 |
| 抽象域／可达性 | sound enclosure 认证 top-1 或关系性质；验证失败可能意味着包络过松 | ce-gehr2018、ce-singh2019、ce-kotha2023、ce-clarke2000cegar |
| Transformer 专用计算界 | 点积、softmax、归一化与多轴相关性 | ce-shi2020、ce-bonaert2021、ce-ataei2026、ce-liu2026 |
| 数学任务或分布 | 对参考程序或已声明生成属性的比较 | [跨长度 Max-of-K](../papers/ce-fable2026.md)、ce-somani2026、ce-wadhwa2025、ce-torchlean2026 |
| 障碍 | 求解成本、过宽上包络、替身保真差及部署语义差 | ce-saelzer2023、ce-ataei2026、ce-ladner2026 |

对模型的 logit 界 $\|f-\tilde f\|_\infty\le\epsilon$，若替身的正确标签对每个竞争者的差严格大于 $2\epsilon$，原模型仍有同一严格 argmax。这个推理在替身已证明预测规范标签的域上提供任务语义保证。跨层替换还需保证传播状态落入下一层证书的输入域。 [有限域电路](../papers/ce-somani2026.md) · [IRN 组合条件](https://arxiv.org/html/2609.15533)

固定模型与规范后，可同时比较证书覆盖域、重放成功的真实反例、假反例和生成/复核耗时。量化权重、精确实数和部署浮点各有算术约定。
