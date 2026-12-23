# 贡献定位与最接近的先例

核查日期为 2026-12-23 UTC。以下按论文实际要用的命题比较，预印本按可查版本处理。对既有 3E.2 中更广的研究保留 [原审查](../phase3e2/ORIGINALITY.md) 和 [文献清单](../phase3e2/LITERATURE.md)。本次没有向知识库写入新论文记录。下文“本次候选”表示已写出推导，仍需对可能的等价表述独立核对。不能因没有检索到就宣布首创。

## 最值得争取的三项贡献

| 优先级 | 可供检验的具体增量 | 最接近的先例及限制 |
|---|---|---|
| 1 | **同时给当前已证质量与同语法语义上限**。同一批有符号 FP32 表一正一反，从权重限定所有可行全序，在任意切口向量上界定剩余可改进量，并定位换求解器也无法消除的损失。 | [Gross 等，NeurIPS 2024，附录 A.7 和 E](https://arxiv.org/pdf/2406.11779#page=22) 直接给出 Max-of-K 性能保证与证明开销的背景，并讨论实际浮点与实数的差距。[Marzari 等，IJCAI 2023](https://www.ijcai.org/proceedings/2023/25) 研究违规输入计数。[Boetius 等，ICML 2025](https://proceedings.mlr.press/v267/boetius25a.html) 已对输出事件概率作上下界细化。此处上界约束固定证据语言可达到的最佳通过量，它可严格低于真实正确率。须展示与只夹逼真实概率的区别。 |
| 2 | **两种证据语言在同一输入域的精确预算反转**。同一有向匹配同时实现两个最坏值。秩字可行性由共享末标号的边分组刻画。所有预算同时最坏、偶预算常差与真实图实现构成同一主张。 | [Bhangale 和 Zhang，ICALP 2026，第 2–3 节](https://drops.dagstuhl.de/storage/00lipics/lipics-vol374-icalp2026/html/LIPIcs.ICALP.2026.29/LIPIcs.ICALP.2026.29.html) 的 generalized min-sum set cover 允许在一条边最后一个顶点出现时完成该边。其分数按边求和。这里按**不同的末秩**一次扣掉该秩全部成员，多个边可共付，并限制二值输出相邻变化数。不交边且满档时，排序子问题与已知完成时刻问题很接近，不能只主张“最后出现的位置”。 |
| 3 | **给出能核验的最优性见证与稳定代价**。在点反例信息模型中，普遍包含所需反例类型数有精确表达式。核改变后增加一个切口即可限制损失，单切口且不增预算时有另一锐界。 | [Rivest 的 Learning Decision Lists](https://people.csail.mit.edu/rivest/pubs/Riv87b.pdf) 及 [Angelino 等的最优规则表 CORELS](https://jmlr.org/papers/v18/17-716.html) 已研究规则表学习及最优性证明。[Podolskii 和 Prior，ICALP 2026](https://drops.dagstuhl.de/storage/00lipics/lipics-vol374-icalp2026/html/LIPIcs.ICALP.2026.148/LIPIcs.ICALP.2026.148.html) 已把输出交替次数作为复杂度。本工作相对的是固定符号出现测试、全域单侧可靠、按词数加权和已核验的反例接口。P1 的大部分逻辑由旧 D1–D2 导出，候选增量主要是给定负点接口下的最少清单与可执行上界。 |

## 绝不能单独作为创新主张的内容

1. **定义或恒等式。** 定义资源上限下的最大质量、作损失望远镜分解、用包含得单调性均属于基本工具。[PartialKC](https://arxiv.org/abs/2212.09390) 已有随时可停的模型计数。全预算最优曲线也不同于一个随时停止的程序。这个区分用来管住量词。
2. **浮点和注意力的基础方法。** [Blanchard、Higham、Higham 的 Theorem 4.3](https://arxiv.org/pdf/1909.03469#page=12) 已分析平移 softmax。[Murray 的浮点执行鲁棒认证](https://arxiv.org/abs/2603.13334) 已分别控制真实浮点执行与实数模型偏离。[TorchLean 附录 C](https://arxiv.org/pdf/2602.22631#page=34) 区分算子数学语义和具体后端。不能把半 ULP、严格舍入、实数到浮点转移本身写成新方法。本文须保留对指定图每个判定的符号保证和位串检查。
3. **注意力极值。** [Ataei 的定理 7 及固定查询讨论](https://arxiv.org/html/2611.00585v1) 已处理固定查询和有限替换集等条件下可分的精确极值。[Vertex-Softmax](https://arxiv.org/abs/2605.10974) 在分数区间中优化下游线性目标。可比差异是本项目固定移动峰值、共同分母和逐步 FP32 舍入，并估计最优分组可达量。不同的图或不确定集不作速度优劣排名。
4. **组合优化的通用步骤。** 位置上界对应的可行族与 [Klivans 的 shifted matroid complexes](https://www.dam.brown.edu/people/cklivans/matroids_cjk.pdf) 一致。用后缀计数、排序、稳定前移和背包最大化不单列优先权。关于最小并集、线性排列、链补全的旧推导见 [位置审稿](../phase3e2/verification/scale_review/DEADLINES.md)。[Bliznets 等，Lemma 5.2 和 Claim 5.3](https://arxiv.org/pdf/1508.05282#page=21) 已有相同的双副本纯组合归约，维持原撤回。
5. **证明更小和更快。** [Isac 等，VMCAI 2026](https://theory.stanford.edu/~barrett/pubs/IRW%2B26-abstract.html) 已对 DNN 不可满足证明做依赖消除与压缩。旧树 69.30% 的中位节省是固定实现结果，不能据此声称一般性证明最小化。需要为正证、负证和验证最优性分别记账。
6. **矩形、秩和覆盖。** [Akbari、Cameron、Khosrovshahi 的命题 17](https://webspace.maths.qmul.ac.uk/p.j.cameron/preprints/ranksign.pdf#page=20) 已给定秩无向图的对称极值。[Gruber 的定理 4](https://arxiv.org/pdf/1101.1291#page=3) 和诱导三角子阵给出相邻的非零数下界。双轴树的代价和每个预算同时达到最坏的结论还须和 [既有复核](../phase3e2/capacity/asym_review/SOURCES.md) 一起定位。

7. **最少点证与交换类。** [Buhrman 和 de Wolf，第 4.1–4.2 节](https://homepages.cwi.nl/~rdewolf/publ/other/tcs.pdf#page=6) 已区分给定输入的最小证书、敏感性和块敏感性。[Lampis，定义 3.1 和引理 3.2](https://www.lamsade.dauphine.fr/~mlampis/papers/diss.pdf#page=34) 用可换顶点的类型划分压缩图问题。不能声称独创了上述一般原则。本文要核对的是超边完成时的整秩取舍、切口预算下的类计数递推，以及在隐式计算图上用附加正负证据确定一个最优值向量的详细接口。较大字母表的两种求法共用类型划分。完整查重还包括超图类型与交替限制的相关结果。

## 成稿前必须解决的查重风险

- 用词的出现向量表示排序分组，将 0/1 颜色序列视作反向读取的决策表。进一步检索带拒绝选项、单侧错误、规则表交替数、最少反例教学集和离散挑战证书。若已有等价的 P1 清单，改作引理，保留浮点上界连接与实证检查。
- 搜索多个边共用一个末位置、按不同末位置收费的超图布局、批处理完成时刻和集合排序。特别核对 [Damaschke 的右端点之和](https://doi.org/10.1007/978-3-030-48966-3_17)。本次仅能核到该项的可检索摘要，不能声称已排除正文中的等价定理。必须区分不交边特例与重合边、交替预算、相同算术下的两语法反转整个组合。
- 对一维有序出现测试与二维子集切分，分别检查树中内部节点总数、证书字节、最坏路径深度、允许的误差方向和可见输入。计费不同仅说明定理不能直接替换，不自动构成创新。
- 若 T2 的一般刻画被证明是标准调度可行性的直接特例，独立主张收窄为 T3 的同时极值、同图实现及 T1 的语义最优性证书。若连这些也有等价先例，保留实证与严格算法，重新评估理论论文定位。
