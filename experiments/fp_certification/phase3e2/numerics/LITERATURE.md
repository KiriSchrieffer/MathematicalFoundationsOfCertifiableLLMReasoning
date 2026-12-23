# 数值部分的原始文献核对与原创性边界

核对日期为 2026 年 12 月 22 日。以原论文或作者技术资料为准。下列部分工作为预印本，本文不把预印本当作已通过同行评审的结论。检索覆盖固定查询的注意力优化、浮点网络认证、误差传播、精确累加、带群标签的最短路和整数规划对偶。没有得到支持“首次解决严格浮点 Transformer 认证”这类宽泛主张的证据。

## 1　注意力认证、联合优化和程序语义

- Gross 等的 [Compact Proofs of Model Performance via Mechanistic Interpretability](https://arxiv.org/abs/2406.11779) 提供 Max-of-K 模型、分组性能下界与跨随机种子复核这一研究背景。本工作复用了这一问题设置。训练任务、模型集合和将输入成组验证的基本想法不列为新贡献。
- Rezazadeh 与 Gholami Davoodi 的 [Vertex-Softmax](https://arxiv.org/html/2605.10974v1) 根据下游线性目标直接优化分数盒内的实数 softmax。把目标方向纳入证明、利用归一化结构以及排序后只看阈值顶点，已有明确先例。
- Ataei 的 [Conic Certification of Transformer Attention](https://arxiv.org/html/2611.00585v1) 中定理 7 与备注 3 已直接处理固定查询和列举 token 替换的实数最坏情况。命题 17 和引理 19 讨论逐算子放松累加各自极值会损失联合信息。其二阶扰动分析与本项目的离散浮点包络目标不同，但“分离极值会松”这一概念不能主张为新发现。本文的可区分内容是 [GAPS.md](GAPS.md) 中针对固定旧误差表的三步精确分解、每一步的零增益条件及与真实历史输入的逐方向核对。
- Murray 的 [Lipschitz-Based Robustness Certification Under Floating-Point Execution](https://arxiv.org/abs/2603.13334) 明确要求对网络执行和认证计算本身的舍入同时给出可靠性保证。其对象是 Lipschitz 判据，所用研究原则与本项目共通。
- Zhang 等的 [Certunda](https://arxiv.org/html/2612.12468v1) 讨论逐存值的正确舍入、BF16 注意力跨分块一致和困难输出重算，特别参见第 4、5 节。其目标是独立实现间得到相同位串。这里的目标限定为固定 binary32 左结合计算图下成组输入的分类裕量，保留原图规定的每次舍入，不能据此推出任意设备实现都一致。

## 2　局部误差和可表示性

- Miné 的 [Relational Abstract Domains for the Detection of Floating-Point Run-Time Errors](https://arxiv.org/abs/cs/0703077) 把浮点表达式表示为含区间系数的线性形式。de Dinechin、Lauter、Melquiond 的 [Gappa 实例论文](https://guillaume.melquiond.fr/doc/10-tc.pdf#page=6) 及 [Gappa 形式化说明](https://gappa.gitlabpages.inria.fr/gappa/formalizing.html) 使用固定位格与有效位数谓词证明中间运算精确。对有符号误差进行方向投影、利用二次幂格距消去舍入误差及独立检查数值证明都有长期先例。
- [PRECiSA 4.0](https://link.springer.com/chapter/10.1007/978-3-031-71177-0_2) 讨论严谨浮点误差估计与全局优化。本文的条件分母、误差交集以及只重算部分列的选择须表述为对固定图的具体设计。基础区间算术、半 ULP 以及误差界取交没有一般方法层面的优先权主张。
- D. K. Zhang 与 Aiken 的 [Automatic Verification of Floating-Point Accumulation Networks](https://arxiv.org/pdf/2505.18791#page=10) 定义 4 的 SELTZO 抽象已经精细跟踪符号、指数和有效数前后连续零或一的长度，用于浮点累加网络验证。故统计尾零与最高有效位本身不新。
- Rhyner 等的 [CertiSum 第 3.1 节](https://arxiv.org/pdf/2611.21584#page=5) 和附录 B.1 对固定点积的所有重排与分组给出共同二次幂网格、绝对值总量和指数保护的充分条件。其原问题还允许重新计算未通过项。本文 [PATH.md](PATH.md) 的目标是对**显式 DAG 上已固定且可表示的操作数**给出每步无损所需精度的充要值，区分最终和、原序前缀、保序括号化与任意重排。它没有对依赖未来分母的实际乘积直接给出完整判据，也没有解决“允许中间舍入而最终仍正确”这一更一般问题。
- [MPFR 手册 4.2.1](https://www.mpfr.org/mpfr-4.2.1/mpfr.html) 是 [独立指数审计](NATIVE_REVIEW.md) 的函数语义依据。定向舍入比较与无法区分则增精或拒绝均为标准方法。

## 3　图论临近结果

- Tang 等的 [Discriminative Segmental Cascades for Feature-Rich Phone Recognition](https://people.csail.mit.edu/haotang/pub/asru2015.pdf#page=3) 通过边的条件最大路径值做筛选，已经利用“通过高分路径的每条边条件最优值都不低”这一点。前后向动态规划计算条件极值是标准算法。
- Iwata 与 Yamaguchi 的 [Finding a Shortest Non-zero Path in Group-Labeled Graphs](https://arxiv.org/abs/1906.04062) 研究带群标签的最短非零路径。Hörsch、Imolay、Mizutani、Oki、Schwarcz 的 [Problems on Group-labeled Matroid Bases，附录 A 定理 A.1](https://arxiv.org/pdf/2402.16259#page=34) 给出保守权有向图最短非零游走算法。这是最接近 [PATH.md 定理 A](PATH.md) 的问题族。单个模数 $g$ 下，给边标记 $w_e\bmod g$，在 DAG 中把优化权改为 $-w_e$，既有定理即能找出权最大的非整除路径。按每个有效位阈值分别做也能构成一种精度检测算法。故不能主张此前没有可用解法。
- 本项目给出更具体的统一证据形式。一次前后向计算的极值表同时决定每个上、下阈值的路径和值所生成的整数子群，并直接给出最坏必要精度与可达反例。当前核对的原文中未找到这组结论的一致表述。这只支持将该定理及其浮点用途列为候选贡献。它也可能是既有图势方法可直接推出的推论，仍需保留这个保守判断。

**关于阈值标签的补充核对。** [PATH.md](PATH.md) 中的阿贝尔标签加强可以按实际顺序推广到任意群。固定相容的最优前缀与后缀，令其标签积为 $A_v,B_v$，令原边标签为 $\ell_e$。则 $L(P_e)=A_u\ell_eB_v,\ L(P_v)=A_vB_v$。沿一条完整路径顺序写出
$$
 L(P)=L(P_{e_1})L(P_{v_1})^{-1}L(P_{e_2})\cdots L(P_{v_{k-1}})^{-1}L(P_{e_k}).
$$
相邻项中的 $B_v(B_v^{-1}A_v^{-1})A_v$ 恰好消去，完全不依赖交换性。每个内部 $P_v$ 仍可通过固定的最优出边作为某个 $P_e$。因此阈值以上路径标签所生成的子群也由相应边见证生成。此补充说明与非零路径文献的接近程度，不改变已执行的整数精度试验。

## 4　对偶与主张范围

Geoffrion 的 [Lagrangean Relaxation for Integer Programming，1974 原文重印](https://www.anderson.ucla.edu/faculty_pages/art.geoffrion/home/docs/Ch%209%20from%2050%20Years%20of%20Integer%20Programming.pdf#page=13) 已建立拉格朗日松弛、保留特殊可分结构与凸包最优值的关系。下包络、活跃斜率和一维凸化均属成熟工具。[METHODS.md](METHODS.md) 可检验的专项内容是分母一致性等式的四个端点组合、旧三种判据在同系数下的嵌入、独立验证乘子的线性扫描、实际滞留差距和定向局部误差组合。

最稳妥的研究主张是三类结果的严格限定。其一，给定冻结图与旧误差表时可定量解释实测的改善及零改善。其二，已固定边权的 DAG 上可一次求得多种归约顺序的最坏有效位需求。其三，组合局部算术与独立见证能在历史固定触发集上减少漏证。扩大到所有模型、一般 Transformer 或端到端加速需要单独证据。
