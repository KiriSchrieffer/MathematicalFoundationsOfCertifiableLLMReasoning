# 原始来源核对与主张边界

检索与复核截至 2026-12-22 UTC。使用论文正文、作者版本、会议论文和官方证明资料。检索包括经典名称与可等价归约的问题。近年的 arXiv 资料仅按可核预印本使用。没有把检索未命中当作优先权。下列为主线，分支另附更细的节号、条件、例外和已撤回的初步判断。

## 1　验证的对象与计算预算

- [Gross 等，Compact Proofs of Model Performance via Mechanistic Interpretability，正文及附录 A.7](https://arxiv.org/pdf/2406.11779#page=22) 直接提供 Max-of-K、性能下界与证明计算代价的研究背景。A.7 建议通过稳健性控制处理真实执行与实数模型的差距，并将完成这一环节留待后续。现项目针对一个指定的离散求值图。任务、模型、组合分组和通过压缩理解算法均有清晰前身。
- [Marzari 等，IJCAI 2023 的 #DNN-Verification](https://www.ijcai.org/proceedings/2023/25) 直接以违规输入数为问题。[Boetius 等，ICML 2025](https://proceedings.mlr.press/v267/boetius25a.html) 通过分支定界逼近概率，并在规定条件下给出完备性。[Lai 等，PartialKC](https://arxiv.org/abs/2212.09390) 属于随时可停的计数算法。已知覆盖率下界、计数和双向夹逼不能独占。本文档中的 $C^*$ 另把**规定资源内可支付的可核验证据集合**及其最优值作为研究对象。实际程序可达量与理想最优值分别计量。
- [El-Yaniv、Wiener，Agnostic Selective Classification](https://proceedings.neurips.cc/paper_files/paper/2011/file/4b6538a44a1dfdc2b83477cd76dee98e-Paper.pdf) 使用选择性分类的风险与覆盖。本文要求全部受理成员逐点可靠，域、证据语法、拒绝和计算代价固定。样本上的平均风险不证明有限域零错误接受。[Gopalan 等的有限宽分支程序计数](https://arxiv.org/abs/1008.3187) 对若干计数问题给出近似算法，其结构与有限状态的分组证明接近，不能把这里的全部精确计数转称该文式的近似方案。
- [分数覆盖与矩形表示](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.STACS.2017.23) 说明一侧无误覆盖、分数覆盖和离散覆盖的区别已有经典工具。[Rockafellar 与 Uryasev，定理 10](https://sites.math.washington.edu/~rtr/papers/rtr187-CVaR2.pdf) 给出与密度上限下尾部平均同构的阈值表示。[测度比较 M1–M3](distribution/CAPACITY.md) 采用有限极小极大与这些成熟工具，定位为解释与核验方法，未主张一般凸对偶创新。

## 2　注意力及浮点语义

- [Blanchard、Higham、Higham，定理 4.3](https://arxiv.org/pdf/1909.03469) 已分析平移 softmax 的舍入误差。指数平移与正缩放是基本方法。[S1](scale/THEORY.md) 的限定用处在于，保持真实 FP32 峰值减法、指数与分母求和的每一步，以同一个实比例统一包围所有移动峰值并恢复逐位置可加的下界。分数精确、忽略指数舍入或直接把原图改成以全局常量为峰值，都不能替代这里的证明。
- [Vertex-Softmax](https://arxiv.org/abs/2605.10974) 处理给定分数盒内面向下游线性目标的精确优化。[Conic Certification of Transformer Attention](https://arxiv.org/abs/2611.00585) 的定理 7 与备注 3 已给固定查询或列举替换时的可计算性，其命题 17、引理 19 等也涉及联合放松与逐算子处理的松弛差。故不将使用下游方向、共享分母或联合极值不劣视为本阶段独有。S2 的固定基数最优、排序与强制一个位置也有直接的交换证明，研究价值更多在于和上述严格算术、双向证据及大域计数的结合。
- [TorchLean](https://arxiv.org/pdf/2602.22631#page=34) 区分在数学算子语义中的证明与具体后端运行。[Murray 的浮点执行鲁棒性认证](https://arxiv.org/abs/2603.13334) 已明确指出实数证书并不能自动覆盖部署舍入。[Certunda](https://arxiv.org/abs/2612.12468) 研究正确舍入与不同实现间的位一致。此处的二进制分类证据只绑定规定图，没有形式化证明任意 GPU 或库版本均实现它。
- [Miné 的关系抽象域](https://arxiv.org/abs/cs/0703077)、[Gappa](https://guillaume.melquiond.fr/doc/10-tc.pdf)、[PRECiSA](https://link.springer.com/chapter/10.1007/978-3-031-71177-0_2) 和 [Zhang、Aiken 的浮点累加网络分析](https://arxiv.org/pdf/2505.18791) 给出误差传播、位格与精确性的背景。区间、半 ULP、前缀枚举、最后格边界、增精重算和单位舍入误差不是新工具。关于多头乘子、可达分母、整条 DAG 的条件精度及其与已知群标签路径算法的关系，见 [数值专册](numerics/LITERATURE.md) 和 [固定系数试验](numerics/RESULTS.md)。

## 3　秩、无误矩形与分轴二分

- [Akbari、Cameron、Khosrovshahi，第 9 节命题 17](https://webspace.maths.qmul.ac.uk/p.j.cameron/preprints/ranksign.pdf#page=20) 已给对称二值邻接矩阵的实秩极值。[Gruber，第 4 定理](https://arxiv.org/pdf/1101.1291) 的有向无环集界通过非零对角三角主子阵直接给出补矩阵秩不增加时的整数界。[Swanepoel，引理 41](https://arxiv.org/pdf/1210.0366#page=21) 等包含迹和 Frobenius 范数工具。对应证明关系见 [非对称秩界第 3 节](capacity/RANK.md)。需谨慎评估的增量限于非对称罚项、补矩阵秩升一时的整数修正和等号分类。
- [Agudelo、Monsalve、Rada 的给定秩有向图刻画](https://www.sciencedirect.com/science/article/pii/S0024379519304781)是重要近邻。第二轮通过[带原版页码的正文转载](https://www.academia.edu/118054865/On_the_characterization_of_digraphs_with_given_rank)核对定理 3.9、算法 3.12 及低秩实例。该文从约化二部图构造给定秩的有向图，据此可另行讨论低秩情形。在可读取的正文未见任意实秩的非对称罚系数或完整零元极值。网页提取的公式、图示可能不全，仍不能排除等价推论或其他先例。注意有向邻接、实秩、斜邻接矩阵的秩与给定支撑的最小秩不同。
- [Klauck 的近单色矩形](https://arxiv.org/abs/cs/0208006)、[Jacobs 等的随机相等问题](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.FSTTCS.2025.37)邻近通信问题，但本项目支付的是整棵二分树全部内部节点或分轴次数，所有通过叶必须零误收。划矩形、取秩、逼近对角、二分协议本身不在新主张中。对一组互不同行列的障碍同时达到全部向量预算最坏值、奇偶变化和准确等号的结论见 [标量公式](MATCHING.md) 与 [向量公式](verification/geometry_review/MATCHING_VECTOR.md)。
- [Badanidiyuru、Kleinberg、Lee](https://arxiv.org/pdf/1112.0689#page=9) 已得一般低维覆盖问题的一类贪心 $3/4$ 保证。[二维超体积选点](https://people.mpi-inf.mpg.de/~kbringma/paper/2014GECCO.pdf) 与 [加权区间刺点基数凹性](https://arxiv.org/abs/2611.34089) 直接覆盖嵌套行的若干子问题，不另立原创主张。需要单列的是对二分交换的端点折价、两种预算共享时的取整缺口、未知停止的具体层数界。详见 [几何文献核对](capacity/LITERATURE.md)、[终端分区先例](diagnostics/LITERATURE.md) 和 [二预算独立重审](verification/geometry_review/TWO_AXES.md)。

## 4　排序难度、顺序包含与未知预算

- [Sälzer 等，Transformer 编码器可满足性](https://arxiv.org/abs/2405.18548) 讨论存在满足条件输入的问题。这里的 [排序选择障碍](scale/ORDER.md) 甚至可在域只有 $m^2$ 项、单次全枚举为多项式时出现。基于最大独立集的近似限制依赖 [Zuckerman 的团近似困难性](https://theoryofcomputing.org/articles/v003a006/)。不能把变量规模的不可近似结论直接用于 4-64 的实际求解时间。
- **已撤回纯组合归约的原创性。** [Bliznets 等第 5 节](https://arxiv.org/pdf/1508.05282#page=21) 的引理 5.2 和论断 5.3 从最优线性排列到链补全采用与新推导相同的双副本和补叶。两符号、正集内部相容时的无预算排序落入这个问题。小宽单头网络上的位级实现和三符号时的高阶冲突另见 [模型构造及查重](verification/scale_review/ORDER_REVIEW.md)。
- [Klivans 的移位拟阵](https://www.dam.brown.edu/people/cklivans/matroids_cjk.pdf) 对应单个秩位置界的主序理想。[Minimum k-Union](https://arxiv.org/pdf/1611.07866) 含最紧位置界的一类组合内核。把已有秩字稳定前移可下证什么、何时有等号、某些窄预算下的反例，见 [位向量预算界](verification/scale_review/DEADLINES.md)。
- [Rivest，Learning Decision Lists](https://people.csail.mit.edu/rivest/pubs/Riv87b.pdf) 和 [Stork，OR 先驱](https://webdoc.sub.gwdg.de/ebook/diss/2003/tu-berlin/diss/2001/stork_frederik.pdf) 直接提供相容谓词逐次删除或先驱可行性检查。[集合包含 D1–D3](distribution/ORDER.md) 只将单二符号签名、隐式的可证坏边、均匀上界和普遍支配之间的具体转换列作待评估贡献。
- [Larmore、Hirschberg](https://ics.uci.edu/~dhirschb/pubs/LenLimHuff.pdf) 的 Package-Merge 是两价背包奇偶合包的先例。[Kawase 等](https://arxiv.org/pdf/1803.02565) 的无取消模型已包含固定未知容量下随机性能的障碍方法。两种价格时的基本 $1/2$ 也可直接由随机选价格类别推出。可继续评价逐实例瓶颈路径和等密度的最优中断分布，[说明与构造](verification/scale_review/ONLINE.md) 已区分离线和随时停止。
- [Sharma、Murthy 的非缺陷子集恢复](https://arxiv.org/abs/1502.04169)、[Dagan 等的受限问题](https://arxiv.org/abs/1611.01655) 和 [Bunte、Lapidoth 的任务编码](https://arxiv.org/abs/1401.6338) 分别提供部分无误恢复、受限信息和期望分组体积的先例。均匀样本下的平方和是标准目标。区别限于 [I1–I4](information/THEORY.md) 的强制付费二分、各轴至多 $L$ 类提示、两个子状态、最坏净覆盖和停止者的信息。独立的 [一般权限复核](information/review/GENERAL.md) 及 [私有随机补充](information/referee/PRIVATE_EXTENSIONS.md) 明确了反例、可用性和停止条件。未检出等价形式不能证明优先权。

## 5　检索边界

搜索词包括 compact proofs、model counting、one-sided rectangle partition、rank of digraph、ordered decision lists、chain completion、incremental coverage、unknown capacity、group testing、task encoding、numerical attention verification、rounding cell 和 denominator feasibility。还用等价模型名查重，包括超体积、区间刺点、移位拟阵、线性排列与先驱约束。标题命中、综述和作者摘要用于找原文，未核定的全文缺口保留。后续若取得更接近先例，应缩小相应原创性表述并重做优先级判断。

## 6　追加路线的原始先例

**故障提示与未知停止。** [Generalized Framework for Group Testing，第 2–4 页](https://arxiv.org/pdf/2112.01340#page=3) 已按反馈函数、容量和合法对手系统化讨论组测，主体为非自适应测试。对未知故障数求相对测试成本也有 [2023 年上下界](https://www.sciencedirect.com/science/article/abs/pii/S0166218X23000938) 及 [1.431 竞争算法](https://arxiv.org/abs/2310.09320)。它们以识别全部目标的测试数为主。这里每步在现存失败叶上付费二分，不能把任意两叶合成一次测试，目标为所有停止预算的已证质量。二者的比值和比较分母不可直接换算。[Chen、Li、Li，ICALP 2017 第 5 定理](https://drops.dagstuhl.de/storage/00lipics/lipics-vol080-icalp2017/LIPIcs.ICALP.2017.11/LIPIcs.ICALP.2017.11.pdf#page=7) 的连续区间在线散布与单轴首个收益的切口间距有关。该常数用于连续间距，而 [I9 的倒推](information/GAIN.md) 依赖有限整数格、全失败历史、恰好可整分的终局叶数以及两个未知量。

**带权资源。** [Ogryczak 与 Tamir，2003](https://www.ia.pw.edu.pl/~wogrycza/publikacje/artykuly/myipl03.pdf) 的前若干大项和阈值表示，[Federgruen 与 Groenevelt，1986](https://business.columbia.edu/sites/default/files-efs/pubfiles/4071/federgruen_greedy_procedure.pdf) 的可分资源分配和 [Fenwick 频数表](https://doi.org/10.1002/spe.4380240306) 都是已有工具。新候选落在 [I11 的固定标记对手和单点提示策略同时取等](information/WEIGHTED.md) 及 I12 对整条预算曲线的具体复杂度。方法和模型的独立检查见 [全反馈带权复核](information/weighted_review/README.md)。还核对了[带权集合抽样](https://people.csail.mit.edu/jayadev/papers/isit-15.pdf)和[广义组测](https://proceedings.mlr.press/v151/cheng22a/cheng22a.pdf)，不主张首次把权重或附加反馈引入组查询。

**有序浮点链。** [Bagnara 等的浮点过滤](https://link.springer.com/article/10.1007/s10601-021-09322-9)已使用二进位结构、前驱、后继和逆向过滤。[Zippo、Nikolaus、Stea，定理 15](https://link.springer.com/article/10.1007/s10626-022-00373-5) 包含单调最终伪周期函数复合的一般结果。[Mohri 的转换器最小化](https://www.sciencedirect.com/science/article/pii/S0304397598001157)及 [Hooker 的决策图](https://johnhooker.tepper.cmu.edu/DDandDP2.pdf#page=6) 给出按未来相同行为合并状态的一般背景。[R4](residue/THEORY.md) 的具体目标是两初始等差格、定向差、两条固定最近偶加法链，需按每一步实际原始和的格距取共同分段。最大格距引出的三平台及只依赖正向单调端点的检查器是可以精确比对的部分。R6 的状态合并不声称最小状态机。另见 [格点及条件乘积](rounding/review/README.md)、[残差和伪周期先例](residue/review/LITERATURE.md)。

**读出扰动。** [Weng 等，AAAI 2020](https://mitibm.mit.edu/wp-content/uploads/2023/03/6105-Article-Text-9330-1-10-20200513.pdf#page=3) 已研究权重区间下的预测保证。[BFAVerifier](https://arxiv.org/abs/2502.16286) 和 [mBFV](https://arxiv.org/abs/2610.08876) 涉及单个或多个量化参数同时变化。[Martins 的多目标路径](https://www.sciencedirect.com/science/article/pii/0377221784900778) 是非支配标签的经典先例。这里 [U1](perturb/THEORY.md) 的半径由有限 binary32 数值顺序定义，按共享行预算付费，保留每列实际有序舍入，求逐输入失去严格预测的最小行数。改变位模式的个数、改变数值的相邻步数和每行是否付费是三种不同约束。[权重审稿](perturb/review/LITERATURE.md) 还区分共同反例和逐输入最坏扰动。

**非对称罚项复审。** 从一般非负权到半完全支撑采用 [Motzkin–Straus 的图上极值办法](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/AC3CC45896B053B75C856F25829CA95C/S0008414X00039493a.pdf/maxima-for-graphs-and-a-new-proof-of-a-theorem-of-turan.pdf)。补矩阵具有 [fooling-set 矩阵](https://arxiv.org/pdf/1208.2920#page=1) 的指定非零模式。给定秩的是 $A$，补矩阵 $J-A$ 的秩可能升一，[矩阵的补秩关系](https://doi.org/10.1515/math-2018-0020) 和 [非对称罚项近邻核查](capacity/asym_review/SOURCES.md) 说明为什么这两种限制不得混用。有限枚举只在明确覆盖全部支撑的低秩条件下用作证明。
