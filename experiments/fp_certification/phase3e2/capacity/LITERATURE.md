# 原始来源、可直接推出的结论和待核查边界

本次核对截止 2026-12-22 UTC。把可复用的数学事实、与本问题存在精确归约的旧定理、只在关键词上相近的论文分开列出。已找到直接先例时，不再把相应结论列为独立原创。未检出同一命题不能证明首创。

## 一　非对称零对角秩界

与 [RANK.md](RANK.md) 对照，令 $A$ 是实秩至多 $r$ 的 $s$ 阶零对角二值矩阵，$D=J-A$，$T$ 是 $D$ 的非零元数，$U$ 是两方向不对称的无序对数。

| 核实的原始来源 | 适用范围及对当前命题的影响 |
| --- | --- |
| [Akbari、Cameron、Khosrovshahi，Ranks and signatures of adjacency matrices，§9 命题 17](https://webspace.maths.qmul.ac.uk/p.j.cameron/preprints/ranksign.pdf#page=20) | **对称情形的精确极值已有直接先例。** 给定无向图邻接矩阵实秩，极值由 Turán 图取得。换成有向矩阵只保留双向边，得到 $T+U\ge Q_r(s)$。 |
| [Swanepoel，Sets of unit vectors with small subset sums，引理 41](https://arxiv.org/pdf/1210.0366#page=21) | 经典迹与 Frobenius 范数的秩界适用于非对称矩阵。作用于 $PD$，其中 $P$ 投影到包含 $A$ 列空间的 $r$ 维子空间，就能给出连续主项 $T\ge s^2/r$。该文有更早来源，不能把基本秩不等式归于本研究。 |
| [Gruber，Bounding the Feedback Vertex Number of Digraphs in Terms of Vertex Degrees，定理 4](https://arxiv.org/pdf/1101.1291#page=3) | 非零对角阵的非零模式给出有向图。诱导无环集对应三角可逆主子阵。由定理 4 及按整数行度数取割线得 $T\ge Q_r(s)$，条件是 $\operatorname{rank}D\le r$。割线推导见 [RANK 第 3 节](RANK.md)。原定理陈述的是无环集下界。 |
| [Alon 等，The Minrank of Random Graphs over Arbitrary Fields，引理 2.5](https://www.math.tau.ac.il/~nogaa/PDFS/minrank8.pdf#page=4) | 直接援引前人关于非零对角矩阵秩与支撑数的下界 $n^2/(4k)$。同样约束的是补矩阵的秩。 |
| [Ma、Zhong，Rank relations between a {0, 1}-matrix and its complement](https://doi.org/10.1515/math-2018-0020) | 研究二值矩阵和补矩阵的秩关系。$J-A$ 与去掉对角后的图补矩阵 $J-I-A$ 不能混用。没有从已核对材料中看到所需的非对称弧数锐界。 |
| [Agudelo、Monsalve、Rada，On the characterization of digraphs with given rank](https://www.sciencedirect.com/science/article/pii/S0024379519304781) | **最需留意的近邻。** 原文摘要给出由约化二部图恢复给定秩有向图的分类方法。这里核到出版社摘要，未核到可完整阅读的全部定理。小秩特例可能直接来自其分类，不能据此排除重复。 |
| [Grood 等，Minimum Rank With Zero Diagonal](https://works.swarthmore.edu/fac-math-stat/61/) | 在给定无向支撑下改变非零实权，优化对称零对角矩阵的秩。此处限制了二值性，且允许方向不对称。 |

**需单独评价的增量。** $\operatorname{rank}A\le r$ 只蕴含 $\operatorname{rank}D\le r+1$。当 $\operatorname{rank}D=r+1$，上述无环集推论只给 $Q_{r+1}(s)$。这一分支确有非对称取等样本。独立推导保留了投影误差中的反对称项，得到 $T\ge s^2/r+(r-2)U/(3r-4)$，并证明了完整的整数修正和等号分类。没有证明 $U$ 的系数本身最优。对称 Turán 极值、迹秩基本不等式、无环集界和复制顶点的加权方法均已有成熟先例。

**所查等价表述。** 分别用实秩给定的无环路有向图最大弧数、零对角 0-1 矩阵最多的 1、非零对角的最低支撑数、矩阵与补矩阵的秩、非对称 Turán 界、近似相等判别、定向双团分割等英文检索词核对。尚未在可核对原文中查到同时覆盖补秩上升分支和上述等号分类的定理。不能作为全面书目检索的替代。

## 二　相等判别、分割树与矩形

- [Jacobs 等，Communication Complexity of Equality and Error-Correcting Codes，特别是引理 29 及其单侧错误推论](https://drops.dagstuhl.de/storage/00lipics/lipics-vol360-fsttcs2025/html/LIPIcs.FSTTCS.2025.37/LIPIcs.FSTTCS.2025.37.html) 由公共随机性和通信协议得到纠错码。把两个对角输入送入同一通信叶导致交叉输入同叶，这部分论证是先例。我们的预算计算二分总数或互斥正矩形数，允许永久未证，未给随机协议的最坏比特数或编码率下界。
- [Lalonde、Mande、de Wolf，Tight Bounds for the Randomized and Quantum Communication Complexities of Equality with Small Error](https://arxiv.org/abs/2107.11806) 给出多种通信模型的低误差代价。低秩近似矩阵可以有非二值项。这里接受矩阵是确定性、零对角且二值，要求每个接受矩形都可靠。
- [Ordered biclique partitions and communication complexity problems](https://www.sciencedirect.com/science/article/pii/S0166218X14004740) 的完整覆盖要求每条无向边至少一个方向被覆盖，两次覆盖时两方向相反。这里可以同时放弃两方向，并单计未证质量。在没有重叠计数时，$b$ 个有向矩形的指示矩阵之和具有实秩至多 $b$，此标准论证不能用于重叠的布尔并集。
- [Avellaneda、Villemaire，Undercover Boolean Matrix Factorization with MaxSAT，定义 3](https://cdn.aaai.org/ojs/20280/20280-13-24293-1-2-20220628.pdf#page=2) 给出了禁止假阳性且允许重叠的 $k$ 项布尔分解问题。计数测度下这正是 $\overline C_G(k)$。本研究另行要求互斥，并在嵌套行上证明允许重叠时没有优势。

## 三　已知局部得分表下的容量与前缀次序

1. [Dilworth 的分链定理](https://mathweb.ucsd.edu/~asuk/dilworth.pdf) 和 [Alecu 等对链图及准链图的讨论](https://link.springer.com/article/10.1007/s00453-022-01019-6) 给出偏序宽度和行邻域嵌套的既有背景。以链划分后每列触及的最多链数 $\lambda$ 控制正矩形代价，是针对当前证据代价的推导。最小链数划分未必使 $\lambda$ 最小。
2. [Bringmann、Friedrich、Klitzke，Two-dimensional Subset Selection for Hypervolume and Epsilon-Indicator，定理 1](https://people.mpi-inf.mpg.de/~kbringma/paper/2014GECCO.pdf) 已给高效二维超体积子集选择算法。嵌套行按累计宽和高编码后优化角点完全落在这个问题中。这里保留直接动态规划及互斥条带解码，没有主张改进已知运行时间。[Bringmann、Cabello、Emmerich 的三维结果](https://arxiv.org/abs/1803.00849) 涉及原点锚定长方体，不能不经归约用作当前有浮点结构的子问题的困难性证明。
3. [Brank、Hočevar，Concavity of cardinality-constrained interval stabbing and interval cover problems](https://arxiv.org/pdf/2611.34089) 已证明加权区间刺点的基数凹性。每个格子可被命中的角点构成区间，所以正矩形预算前沿的离散凹性是直接推论。二分支付要另见 [Ferrers 研究](../diagnostics/FERRERS.md)。
4. **任意层数贪心 $3/4$ 有直接先例。** [Badanidiyuru、Kleinberg、Lee，Approximating Low-Dimensional Coverage Problems，定义 4.1、定理 4.2 和 B.2](https://arxiv.org/pdf/1112.0689#page=9) 已给出覆盖重数为 2 的结论。对固定最优角点集，命中角点 $i$ 且也命中最优集的区间，一定命中 $i$ 左右最近的两个最优角点之一。也可把区间 $[l,r]$ 映到 $(X,Y)=(l+r,lr)$，选择角点 $i$ 就是取半平面 $Y\le iX-i^2$。单位权和整数重复权可直接归约。一般非负权和任意平局选择由 [PREFIX 中独立的加权推导](PREFIX.md) 处理。另有 [Har-Peled、Cheng 的区间覆盖点结果](https://arxiv.org/abs/2110.14528)，其选取对象为区间，和选点命中区间的方向相反。
5. [Guerreiro 等，Greedy Hypervolume Subset Selection in Low Dimensions](https://eden.dei.uc.pt/~cmfonsec/GreedyHSS-ECJ2016-authorVersion.pdf) 已研究低维超体积的逐步贪心。[Bernstein 等的增量最大化框架](https://link.springer.com/article/10.1007/s10107-020-01576-0) 和 [Bienkowski 等，Incremental Submodular Maximization](https://arxiv.org/pdf/2606.28558) 已研究同一顺序应对全部停止位置，后者用离线最优除以所得值。这里采用其倒数。现有检索的相近结果没有直接给出恰有三层且正乘积测度时的最优确定性前缀比 $\cos(\pi/7)$，也没有直接给出该限制下的贪心界 $(2+\sqrt2)/4$。两者均仅列为候选局部新结论。

## 四　与模型认证的关系

[Gross 等，Compact Proofs of Model Performance via Mechanistic Interpretability](https://arxiv.org/pdf/2406.11779v14) 已研究该模型族的紧凑性能证明。[Ataei，Conic Certification of Transformer Attention](https://arxiv.org/html/2611.00585v1) 涉及固定查询和枚举替换集时的最坏情形计算。这里固定舍入图、局部 F4 计分表、最大分数分支和容许输入积，再比较不同正证书预算能达到的质量。把这些表当作公开信息时，未知判定反馈的黑箱下界不再适用。也不能把上述既有固定查询结果解释为本研究首次给出的可分运算。
