# 有限状态合并、舍入误差与固定加法后缀的先例

核对的是下列论文原文、作者稿或原出版页面。主要问题包括带权自动机中未来行为等价、整数同余与区间抽象、逐项浮点误差、反向舍入单元，以及单调平移函数的复合。已有工作给出了这些领域的基础方法。以下仅划定当前两个专项定理的候选增量，并不宣称优先权已经确定。

## 1　状态合并已有直接的一般框架

- Mehryar Mohri 的 [Minimization algorithms for sequential transducers，2000](https://www.sciencedirect.com/science/article/pii/S0304397598001157) 处理输出为字符串或数值的序列转换器最小化。对有限输入字母和有限累加器，可把读出程序表示成有限带权图。给定相同续接符号时未来增量相同，是足够的等价条件。本目录没有证明该同余划分是最粗划分，也没有取代一般转换器最小化方法。
- J. N. Hooker 的 [Decision Diagrams and Dynamic Programming，第 6–7 页](https://johnhooker.tepper.cmu.edu/DDandDP2.pdf#page=6) 将状态相关代价纳入决策图，论证等价子图合并和规范表示。通过带权图上的最短、最长路径取得两端极值是一般做法。本文可核查的特殊结构在于不先列出全部实达前缀，就能用未来的二进格距给出一个足够安全的商。

## 2　数值格、精确舍入与残差

- Philippe Granger 的 [Static analysis of arithmetical congruences，1989](https://doi.org/10.1080/00207168908803778) 已提出整数同余关系及其与区间边界的组合。以幂次格保存位置、用公约数合并格上范围没有独立的一般优先权。
- Ogita、Rump 和 Oishi 的 [Accurate Sum and Dot Product，2005](https://epubs.siam.org/doi/10.1137/030601818) 是有符号残差和高精度点积算法的重要背景。该路线研究如何改善一组运算数的求和及点积精度。本文固定实际执行的每一步，在多组选项上求既定程序误差的极值。两者都区分了实数理想值与计算值。
- Bagnara 等的 [Exploiting Binary Floating-Point Representations for Constraint Propagation](https://arpi.unipi.it/retrieve/e0d6c930-acb9-fcf8-e053-d805fe0aa794/ulpmax.pdf#page=8) 使用前驱、后继、中点及二进阶结构；后续 [Correct approximation of IEEE 754 floating-point arithmetic for program verification](https://link.springer.com/article/10.1007/s10601-021-09322-9) 给出正反向浮点操作过滤。由一个最近偶结果反求可行原始加数，是本文固定后缀求界的基础，也是一项既有思想。
- D. K. Zhang 和 Aiken 的 [Automatic Verification of Floating-Point Accumulation Networks，CAV 2025](https://theory.stanford.edu/~aiken/publications/papers/cav25.pdf#page=10) 定义 4 的抽象使用符号、指数、有效数前后连续的零和一。它说明利用低位和进位结构验证累加网络已有重要先例。这里的表示限定为已知图序、独立选择符号、一个或多个列的共同输入与指定投影。

## 3　后缀平移及平台数

Zippo、Nikolaus 和 Stea 的 [Extending the network calculus algorithmic toolbox for ultimately pseudo-periodic functions，第 4、5 节及定理 15](https://link.springer.com/article/10.1007/s10626-022-00373-5) 给出最终伪周期函数的上下广义逆、复合闭包和参数计算。对合适的非负单调内函数，他们已经系统使用输入平移与输出增量配合以后继续复合的性质。这是最接近后缀平移论证的一类一般先例。其函数域和最终周期假设不能直接套在跨零、跨阶的整个 binary32 计算上。

[后缀证明](SUFFIX.md) 先限定实际**原始和**的固定指数行程，才以有符号实轴上的等距取整延拓使用两倍最粗格距的共同平移。最粗步骤的输出必是该格距的倍数，由单调性与一个周期上的增量上限得到不超过三个值；于是受约束的双列最小差只需检查各常值段的一端。该具体三段界、严格的受约束 AP 求值及其独立核验，是本次可以明确陈述的专项内容。尚不能仅凭本轮检索判定这一推论此前从未出现。

## 4　可主张与不可主张的范围

在所核来源中没有找到将有限选项读出的后缀模数、最近偶中点排除、按列保留不同可达代表与两端残差价格，以及双列有序后缀的三平台证书完整组合的同构定理。最稳妥的主张是固定语义下的明确算法、充要或充分条件、可执行见证与分离构造。避免把有限状态合并、同余抽象、舍入反解、伪周期函数复合或最短路径本身写成新理论。计数和时间结论只涉及 [独立审稿中的人工例](README.md)，不外推到训练模型。
