# 非对称罚项的原始来源和适用边界

[本次证明](README.md) · [旧稿检索记录](../LITERATURE.md)

截至 2026-12-22 UTC 的定向核对。目标是零对角二值矩阵 $A$ 及实秩上限，权重非负且归一化。核心问题是相较 $\tau\ge1/r$，给每个单向顶点对的权重积还能保留多少统一系数。下列既有结论可直接引用或构成密切先例。未检出同一系数不能证明首创。

## 可直接利用的部分

- [Motzkin、Straus，Maxima for Graphs and a New Proof of a Theorem of Turán，1965，定理 1](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/AC3CC45896B053B75C856F25829CA95C/S0008414X00039493a.pdf/maxima-for-graphs-and-a-new-proof-of-a-theorem-of-turan.pdf#page=1) 给出非负单位总和权重下图边乘积和的精确最大值。对双向边图直接得到 $q_0+2y\ge1/\omega$，其中 $\omega$ 是团数。支撑缩减与内点二次型的一阶条件都属于这一经典方法，不主张为本次创新。
- [Akbari、Cameron、Khosrovshahi，Ranks and signatures of adjacency matrices，命题 17](https://webspace.maths.qmul.ac.uk/p.j.cameron/preprints/ranksign.pdf#page=20) 已给定秩无向图的边数极值。对称时 $y=0$，该先例覆盖整数主值。保留双向边后得出的 Turán 界没有给出所需的正向罚项。
- [Swanepoel，Sets of unit vectors with small subset sums，引理 41](https://arxiv.org/pdf/1210.0366#page=21) 给复矩阵的迹与 Frobenius 范数秩界及等号条件。该文也列有更早来源。将其作用到适当投影后可取得旧稿主项。保留并分解投影误差是本记录需要单独评估的部分。
- [Gruber，Bounding the Feedback Vertex Number of Digraphs in Terms of Vertex Degrees，定理 4](https://arxiv.org/pdf/1101.1291#page=3) 对非零对角支撑有向图给出大诱导无环子图，由三角可逆主子阵得到秩界。可推出补矩阵秩已被同一 $r$ 控制时的旧整数式；这一步本身不给方向不对称罚项。

## 已查近邻及可能重复

- [Agudelo、Monsalve、Rada，On the characterization of digraphs with given rank，Linear Algebra and its Applications 587，2020，215–227](https://doi.org/10.1016/j.laa.2019.11.008)。本次另取得[可读正文](https://www.academia.edu/118054865/On_the_characterization_of_digraphs_with_given_rank)，核对了定理 3.9、算法 3.12 与例 3.13。它已讨论约化有向图的低秩分类及由秩 $2k$ 二部图恢复秩 $k$ 有向图的一般方法。低秩有向图的枚举或分类本身已有明显先例。这里额外限制为半完全支撑，再解权重二次型并计算最优系数；没有在所核对的这些陈述中看到相同的加权罚项。
- [Friesen、Hamed、Lee、Theis，Fooling-sets and rank，式 (1a)、(1b)](https://arxiv.org/pdf/1208.2920#page=1)。半完全支撑中的 $D=J-A$ 正是对角非零、每对相反位置至少一个为零的二值 fooling-set 矩阵。该术语以及按秩限制支撑阶数的问题均已有先例。文中允许任意非零数值的构造不能直接当作当前二值实例，且秩约束施加在 $D$ 与施加在 $A$ 上必须区分。
- [The (minimum) rank of typical fooling set matrices](https://arxiv.org/abs/1608.07038) 考察给定密度的随机零非零模式及其最小秩。随机模式的高概率渐近界与这里对全部确定性二值矩阵、每种非负权重的保证量词不同。
- [Ma、Zhong，Rank relations between a {0, 1}-matrix and its complement](https://doi.org/10.1515/math-2018-0020) 是矩阵与逐元补矩阵秩差的直接近邻。本页按 $\operatorname{rank}(J-A)\le r+1$ 处理，并单独分析补秩多一的分支。图的去自环补矩阵 $J-I-A$ 不可替代此处的 $J-A$。

查找表述包括半完全有向图的邻接矩阵实秩、固定秩有向图的最大弧数、反向边对、fooling-set 矩阵密度、秩和迹不等式中的反对称修正。此次未发现直接给出 [分块系数](README.md)、二值小秩系数表或 [LARGE](LARGE.md) 中整组显式加强的已核实定理。不能排除从更一般的矩阵不等式、低秩有向图分类或其他领域中得到等价结论。四循环置换和全出点本身都是基本构造，本记录仅把它们用于独立检验常数和严格性。
