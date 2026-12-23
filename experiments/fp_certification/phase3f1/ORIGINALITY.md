# 原创性审查　逐命题比对与声明边界

2026-12-23 UTC。先将候选命题还原为等价的组合对象，再检查可得的原论文、会议版本和预印本。另对照 [3E.2 的贡献登记](../phase3e2/ORIGINALITY.md) 及 [3F 原始候选](../phase3f/ORIGINALITY.md)。内部较早阶段已证明某条命题，只能说明本轮应记为沿用。它是否可作为整个项目对外发表的贡献，还要看外部先例、是否已发表和作者归属。以下不授予全球首创性结论。

## 1　直接重合的内容

| 对象 | 可复查的数学对应 | 审查意见 |
|---|---|---|
| 理想容量 $C_b^\Gamma(P)$ | 令 $Y=1$ 当且仅当 $x\in P$，候选正类集合为 $\mathcal F_{\Gamma,b}$。在有限全支持分布下，约束 $\Pr(x\in A,Y=0)\le0$ 等价于 $A\subseteq P$，目标正是最大化 $\Pr(x\in A)$。见 [Gangrade、Kag、Saligrama，AISTATS 2021，第 3 页 OSP-k](https://proceedings.mlr.press/v130/gangrade21a/gangrade21a.pdf#page=3) 和 [Kanade、Thaler，COLT 2014，第 1–2 页](https://proceedings.mlr.press/v35/kanade14.pdf#page=2)。缺少全支持时，零概率误收与逐点可靠需要显式区分。 | 目标函数撤出原创清单。信息来源、证明核与最优性核验仍需论证。 |
| 研究一类验证器的能力极限 | [Salman 等，NeurIPS 2019，第 3 节与附录 B](https://arxiv.org/pdf/1902.08722#page=4) 对逐层凸松弛定义并研究最佳可达界。[多神经元松弛表达力，第 5 节](https://www.mins.ee.ethz.ch/pubs/files/mn-express2024.pdf#page=8) 研究完备性。 | 不能把“关注认证方法自身上限”作为首创。当前对象是整秩规则可交付的正确输入质量。 |
| 秩字和切口 | 令 $x_i$ 表示符号 $i$ 是否出现。逆序读取排列，首个 $x_i=1$ 时输出该标号颜色。非空输入根上总能命中。默认值取末条输出，不增加交替。可对照 [Rivest，Learning Decision Lists](https://people.csail.mit.edu/rivest/pubs/Riv87b.pdf) 和 [Podolskii、Prior，ICALP 2026，定义 8、14](https://drops.dagstuhl.de/storage/00lipics/lipics-vol374-icalp2026/html/LIPIcs.ICALP.2026.148/LIPIcs.ICALP.2026.148.html)。 | 正文字面承认这是固定出现测试的决策表，交替数已被研究。阈值决策表的一般结果不能自动给出本文的单侧容量。 |
| 满档子集寻优 | [Gutfraind、Bradonjić、Novikoff，第 4.2 节 SANIP 与算法 1](https://arxiv.org/pdf/1207.2799#page=8) 允许下一顶点费用依赖已选前缀与位置。给定坏边族，把费用取为 $c(v,S)=w_{\lvert S\rvert+1}\mathbf1\{\exists e\ni v,\ e\subseteq S\cup\{v\}\}$，以命名顶点集为参数，坏边表作为费用函数数据。总费用就是满档损失。该文第 7 定理已用“有任一已访问邻居就付 1”对应独立集。 | 满档的普通子集 DP 为已有框架的特例。加入末色和剩余预算作乘积状态属于常规扩张。 |
| 位置下闭包 | 选中秩递增排列，在短串左侧补零，逐项比较正是后缀支配。见 [Klivans，Shifted Matroid Complexes，定理 2](https://www.dam.brown.edu/people/cklivans/matroids_cjk.pdf#page=4)。其中主序理想对应移位拟阵。 | 单个位置向量的可行族不宜作为新拟阵。一般是多个主序理想之并，加入预算后还受交替限制。 |
| 危险符号的末位置 | 任一总序给每条超边选出最后顶点，边内其余顶点指向它。由总序诱导的定向无环，反向取拓扑序即可重建。见 [Cardinal 等，Combinatorial generation via permutation languages V，第 8、18 页](https://arxiv.org/pdf/2212.03915#page=8)。 | 只给每条坏边指定末符号不构成新定义。T2a 必须具体到可行零位与全前缀条件。 |
| 消除对称性 | [Lampis，定义 3.1 至 3.3](https://www.lamsade.dauphine.fr/~mlampis/papers/diss.pdf#page=34) 用图顶点类型归类。[决策图优化中的变量交换，第 4.2 节](https://people.eecs.berkeley.edu/~alanmi/publications/2005/jmvlsc05.pdf#page=7) 已使用变量交换及质量一致条件。 | T1c 的压缩原则是已知思想。值得保留的是对坏支持的完整轨道核验、整秩阻塞判定、翻转预算和具体实现。 |
| 区间相遇与最小证书 | 对一个单调值向量，独立补全允许两个极端状态，则端点相等恰好意味着所有值固定。把预算和取值阈值分别变成布尔输出可回到 [Buhrman、de Wolf，第 4 节](https://homepages.cwi.nl/~rdewolf/publ/other/tcs.pdf#page=6) 的点复杂度与敏感性。[Blanc 等](https://arxiv.org/abs/2201.07736) 研究寻找证书，[Diwan 等，STACS 2026](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.STACS.2026.32) 区分已知实现后的最小核验成本与最优化查询。 | T1b 的逻辑本身降为基础引理。P2 是按“同类型出现坏点即阻塞”的具体成本化，避免把敏感性或最短证明原理写成新概念。 |
| 任意分布下的生成族 | 在给定坏支持族中找出不能由更小成员的并得到的非空元素，就是并闭族的最小生成基。见 [Eppstein、Falmagne、Uzun，定义 3、定理 10 附近](https://arxiv.org/pdf/0704.2919#page=3)。文献中空并的约定可能不同，空集在此不计点。 | [全测度点数式](MEASURES.md) 的外部增量限于这类证据语法的判别和带不同点价的结果。 |
| 非零对角秩界 | [Gruber，定理 4](https://arxiv.org/pdf/1101.1291#page=3) 给有向图的诱导无环集下界。取非对角非零位置作弧，诱导无环集的主块经重排为可逆三角阵。按整数度插值可推 $Q_k$，详见 [旧推导](../phase3e2/capacity/RANK.md)。对称情形另有 [Akbari 等，命题 17](https://webspace.maths.qmul.ac.uk/p.j.cameron/preprints/ranksign.pdf#page=20)。 | [T3 的短投影证明](T3.md) 可减少依赖，但不单独索取矩阵极值贡献。 |

## 2　最相近但目标有别的先例

### T1 的实际浮点证据

[Gross 等，附录 A.7，尤其第 23 页](https://arxiv.org/pdf/2406.11779#page=22) 已经给出 Max-of-K 的性能保证、不可证量和证明长度比较，并明确讨论实数与浮点间落差。不能把为小型 Transformer 提供非穷举保证本身作为贡献。[Blanchard、Higham、Higham，第 4.3 定理](https://arxiv.org/pdf/1909.03469#page=12) 已研究移位 softmax 舍入误差。[Murray 的浮点执行预印本](https://arxiv.org/abs/2603.13334) 已把模型与验证器的浮点偏差和有限范围纳入可靠性分析。[Ataei，定理 7](https://arxiv.org/html/2611.00585v1) 针对固定查询及独立可变键给出可分的精确最坏值，不能泛称“首次把固定查询的注意力极值可分化”。

真正需要复核的链条是给定原始权重和明确的有序 binary32 语义，将逐对手有向充分条件压缩为必要的纯支持与跨对阻塞，进而界定任意排序、任意结构预算的最大可靠交付量。旧 S1、C1–C3、D1–D2 和正反核的贡献归回原推导，3F 的额外内容是将已知内支持最优性提升到真实严格语义的上界并作残余恢复。这个提法比宣称“解决浮点验证”精确得多。

[Marzari 等，IJCAI 2023](https://www.ijcai.org/proceedings/2023/25) 计数违规输入，[Boetius、Leue、Sutter，ICML 2025](https://proceedings.mlr.press/v267/boetius25a.html) 对神经网络输出事件的概率做上下界细化。[Lai 等的 PartialKC](https://arxiv.org/abs/2212.09390) 研究可随时返回结果的模型计数。此处固定的目标量为 $\max_{A\in\mathcal F_{\Gamma,b},\,A\subseteq P}\mu(A)$。即使已经知道全部真值，仍需解结构优化。反过来，在不知全体真值时，某些预算值也可能已经确定。用 [CORELS 的等价样本界，第 3.14 节](https://www.jmlr.org/papers/volume18/17-716/17-716.pdf#page=24) 可以理解同一个符号支持的成员为什么无法分开，仍需另行处理不同支持之间的阻塞传递。

### T2 的分组、前缀并与命中数

上轮只核到摘要的 Damaschke 文献已补查 [Chalmers 全文，第 224–225 页](https://research.chalmers.se/publication/517517/file/517517_Fulltext.pdf#page=2)。它允许一般严格递增的位置标签。若 $d_r$ 条边在第 $r$ 位完成，目标是 $\sum_r w_r d_r$。本项目满档的目标是 $\sum_r w_r\mathbf1[d_r>0]$。因此**使用非线性位置权并非区分点**。当每条边的结束位置互异时两者相同。在长度固定、两两不交的特例，优先安排短边的原则也可以由完成时间交换直接得到。

一个区分实例是三顶点星，边为 $\{0,1\},\{0,2\}$，秩权 $1,3,5$。把中心置末，本项目一次付 5，按边每条计费共付 10。中心在前两位时均付 $3+5=8$。两种目标的最优序不同。[加权超图版本的公开介绍](https://www.fields.utoronto.ca/talks/Ordering-Problem-Weighted-Hypergraphs) 同样按每条边的右端点加权。这一点也见 [2021 年加权超图论文的 Chalmers 记录](https://research.chalmers.se/en/publication/525415)。对这篇后续论文仅据摘要判断计费定义，未用摘要排除正文中的其他定理。

[Bhangale、Zhang，ICALP 2026，第 1 节](https://drops.dagstuhl.de/storage/00lipics/lipics-vol374-icalp2026/html/LIPIcs.ICALP.2026.29/LIPIcs.ICALP.2026.29.html) 描述的广义最小和集合覆盖在需求 $k_e=|e|$ 时也以最后顶点定义完成时刻。[Happach、Hellerstein、Lidbetter](https://arxiv.org/pdf/2004.05954#page=2) 给出集合链上的最小和框架。星例中收费次数可随路径为 1 或 2，不能直接当成固定前缀集合函数的可加进度增量。以上差异无意排除扩充状态后的其他归约。

建议保留的具体陈述是**相同边长多重集的不交布局在每个正预算严格最坏，任意一个不交可行字都能在交叠布局上增广至少 $s-\tau$ 个接纳位置而不突破正预算**。该构造没有从上述按边完成计价的结论中直接得到。T2a 用于证明这个结论，优先级低于加强结果。

### T3 的轴树、共同实例与算术门槛

[Jacobs 等，FSTTCS 2025，引理 29](https://drops.dagstuhl.de/storage/00lipics/lipics-vol360-fsttcs2025/html/LIPIcs.FSTTCS.2025.37/LIPIcs.FSTTCS.2025.37.html) 已使用相等判定中的通信矩形交叉限制。随机协议深度、布尔矩形覆盖数、全树内部节点数和正矩形个数有不同约束。[旧分轴预算结果](../phase3e2/verification/geometry_review/MATCHING_VECTOR.md) 已有轴树一侧的极值，成稿要交代其依赖。单独说“匹配最坏”不足以定位本阶段的增量。

当前可保留的组合主张是同一有向匹配同时最坏、同一严格浮点图精确实现两种语法、两刀反转、全部正偶预算恒差的**充要门槛** $4s-\lfloor\sqrt{3s^2+1}\rfloor$。特别要注明最后的门槛是抽象整数结论。只有 $2s\le m\le62$ 有本项目的固定精度模板证明。全变差的一般 Lipschitz 性是基本事实，具体族的取等扰动作为短推论。

## 3　保留、降级和待查

- **优先保留理论候选。** T2+ 的逐字增广、严格极值与命中数差，T3+ 的共同极值、准确恒差门槛和有序 FP32 实现。两者都有独立推导和反例边界。本次可核对的文献中未发现包含完整命题的结果。此结论有检索范围限制。
- **优先保留实际核验候选。** T1 的有向语义上界、满档免算与残余支持求精相结合，按每一预算输出可支付的下证和覆盖上限。实训部分展示能单独获证、能共同交付以及固定判据和搜索的差。不要把一项通用的端点单调性包装成整个创新。
- **作为方法或推论。** T1b、T1c、P1、P2、A1、并闭包最少点数、末位替换剪枝和两套动态规划。若原文要求把这些单独称为通用新方法，应撤去该表述。未发现反例不能产生优先权。
- **继续保留查重风险。** 允许未分配请求、只对有完成的时刻收费的调度模型，按交替次数最优的受限决策表、任意损失权重下的有序拒绝，以及给定全部叶数的单侧相等判定，仍是应由第二位研究者独立检索的近邻。不能从四个关键词没有同现推导数学不等价。

## 4　检索记录与权限说明

截至 2026-12-23 UTC，以公开网页、作者稿、会议正文和 arXiv 全文检索，使用下列英文查询族进行同义展开。只把实际打开并能定位内容的资料用于关键比对。没有使用付费索引的全文保证或专利检索。关于优先权的最终表述须再经外部审阅。

| 方向 | 可复现的关键词组合 |
|---|---|
| 认证极限 | `Max-of-K proof length floating point`，`optimal layer-wise convex relaxation barrier`，`expressiveness neural network certification`，`fixed query exact worst case attention` |
| 单侧最优集合 | `selective classification via one-sided prediction`，`positive reliable agnostic learning false negative`，`optimal rule lists equivalent points`，`alternation depth decision lists` |
| 标号与交换 | `shifted matroids principal order ideal`，`hypergraph acyclic orientation heads permutations`，`BDD minimization symmetric variables`，`neighborhood diversity vertex order prefix` |
| 布局 | `MinSumEnds sum of right ends`，`weighted hypergraph ordering`，`generalized min sum set cover completion time`，`shared batch completion cost`，`neighbor aided network installation independent set` |
| 最少证据 | `certificate complexity sensitivity monotone functions`，`query minimization explorable uncertainty`，`optimal verification uncertainty matroid`，`unique base union closed family` |
| 几何 | `communication complexity equality one-sided rectangle leaf partition`，`nonzero diagonal matrix minimum support rank`，`matching bipartite partition binary rank`，`threshold axis split equality protocol` |
