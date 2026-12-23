# 权重扰动与非支配状态的先例边界

[独立复核](README.md) 只涉及固定读出层的相邻可表示值和整行预算。以下来源按原始论文或作者版本核对，未将预印本当作同行评审结果。

- Weng、Zhao、Liu、Chen、Lin 与 Daniel 在 AAAI 2020 的 [Towards Certificated Model Robustness Against Weight Perturbations](https://mitibm.mit.edu/wp-content/uploads/2023/03/6105-Article-Text-9330-1-10-20200513.pdf#page=3) 已对特定层的权重扰动给出输出区间和保持预测的认证半径，并讨论与量化的联系。对权重而非输入作稳健性认证的基本目标已有明确先例。
- Zhang 等的 [Verification of Bit-Flip Attacks against Quantized Neural Networks](https://arxiv.org/abs/2502.16286) 使用符号参数的抽象可达性与精确优化方法研究量化网络的参数位翻转。Duong、Le、Nguyen 与 Nguyen 的 [Towards Verifying Neural Networks Against Multi-Parameter Bit-Flip Perturbations](https://arxiv.org/html/2610.08876v1) 还对多参数同时扰动给出最坏若干项的界传播和分支方法。后者的附录明确给出按层保留最极端若干贡献的实现。本项目使用相邻有限浮点数的有序码位步数，按共享行集合付费。翻转一位存储比特的改变量可以跨过许多可表示值，两种半径不能互换。
- Martins 的 [On a multicriteria shortest path problem，1984](https://www.sciencedirect.com/science/article/pii/0377221784900778) 已建立多目标路径的多标签算法。保留非支配部分解、沿同一后缀比较它们的能力，属于已有方法。这里的非加性细节是每个读出前缀都经历原图规定的 binary32 舍入。需要证明舍入后的逐坐标映射保持偏序，不能只保留一个实数差。独立程序中的两条有序链归并只是这一结构的直接算法结果。
- [Granger 的整数同余分析](https://doi.org/10.1080/00207168908803778) 和 [Bagnara 等对 IEEE 754 操作的组合区间传播](https://link.springer.com/article/10.1007/s10601-021-09322-9) 是离散数域及舍入计算核对的背景。单坐标单调性、端点相交和舍入单元没有一般首创主张。

当前能稳妥区分的内容，是只改动 $U$ 的末层，联合按行收费和码位半径、两列真实有序前缀的阈值 DP、同一行集上的单点完备及条件盒强见证，并把全部行不确定性提前纳入 S1 分列筛查。每个输入第一次可能不严格胜出的费用统一给出所有行预算的点态稳健平台。已有验证工作和多目标标签算法意味着，这个结果更适合表述为指定浮点图与扰动集合的严格定理、证据语言和复核，不能笼统称为首次多参数权重认证或首次 Pareto 剪枝。
