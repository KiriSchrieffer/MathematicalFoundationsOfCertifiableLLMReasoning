# Phase 3E.2 执行记录（UTC）

## A　2026-12-22 06:19–06:23

- Goal 已创建为 active，未设用户未申请的令牌预算。范围和停止条件见 [研究授权](GOALS.md)。
- 已核 3D.2 快照 07d2cd99273cd0c434e8d6454e32f9b867f437f2408e69cfe6442a5ce7cc9ccb（49 源，16 证据，环境一致），3E release 6f5208411367ea015c08638277be592757b7a8aeb7299fd99eee80ace627b1ac（2,946 项）。命令 python -B -m experiments.fp_certification.phase3d2.lock 和 python -B -m experiments.fp_certification.phase3e.manifest。
- 研究分工。主线为能力定义、证据可达性、计算和新实验。同步独立推进双轴前沿与在线性、517 例数据库、数值误差与分母。新目录不受旧子目录写入规范约束，旧目录保持不变。
- 恢复时先读本文件、GOALS.md 以及最晚的实验配置与审计。旧数据只作诊断及配对对照。未经授权不得进入 Phase 3F。

## B　2026-12-22 06:23–06:44

- [恢复清单](logs/restored.json) 核对了所有已锁定字节，另建了 218 个研究文本、程序与条目源文件索引。旧 183 个模型的最后状态最多还可提高约 0.00001684 个百分点。单独所有种子也无法增加 0.1 个百分点。分母为零不计 100% 恢复。
- 建立 [容量分层](THEORY.md) 与 [双轴稀疏障碍极值公式](MATCHING.md)。三条证据分别为对角代表秩与缺弧下界、显式度数排序构造、独立匹配和任意切分 DP。已核 40,900 组匹配参数和 3,030 个小矩阵上的 27,018 个预算组合，见 [验证记录](results/obstructions.json)。待独立审稿及更多先例核查。
- 诊断、容量子系统、数值误差子系统在各自目录内独立推进。首轮诊断发现 130 个混合组、28 个全对组；25 项不能只靠既有判据单点化解决。末端成对前缀和有符号局部误差提供候选，不计入正式新增。
- 工程计划分成同集合、同结果重放的成本比较和新能力实验。纯整数幂级数表、压缩 dyadic 投影、双向稀疏分支、前沿压缩等分别消融。旧档案不作为新算法输入。后续开发程序从原始权重重新生成，不改旧代码。

## B–D　2026-12-22 06:44–07:18

- 从原始位串构造启动层和剩余积域，加入双向可分门槛、按行邻域压缩、H 和定向局部数值证据。求证器和残余叶核验器分开，构表算术作为共享可信基，另以冻结旧实现、独立整数图及 MPFR 交叉检查。见 [求证](cover.py)、[核验](verification/cover.py)、[流程](pipeline.py)、[算术复查](numerics/native_audit.py)。
- `python -B -m experiments.fp_certification.phase3e2.verification.small --full --workers 8 --save` 完整检查了 240 个小模型、834,000 个输入。严格通过数 86,495，严格反证 733,927，目标并列 13,578 留空。正反误判均为零。小域检查范围见 [原始记录](results/small.json)。
- [逐例诊断](diagnostics/README.md) 已保存 517 条关联路径和每个竞争类的证据。[容量计算](capacity/README.md) 已核全部 36,397 个双轴剩余单元，历史单纯 F4 前沿能多证 478 条。新发现的闭式界和在线比率接受第二轮独立审稿。数值分析与异质性在各自目录独立检验。
- 首轮全量执行的审计器误取随机排序最后一条路径的结果。整轮 14 个任务归档隔离，不用于任何统计。改为显式选择 frontier 后从头重跑，`scripts.historical --workers 16` 在 `results/historical_v2` 锁定执行。07:17 UTC 已完成 96 个，零误证、零漏证，含 439 个旧漏证。仅为回顾性研究，尚未启动新队列。

## C–D　2026-12-22 07:19–07:23

- 回顾性 183/183 完成。`python -B -m experiments.fp_certification.phase3e2.scripts.rollup --save` 逐件重读证据，对旧清单、锁定文件、程序、输入和日志再核验，输出 [逐模型表](results/historical_v2/models.csv)、[517 条回查](results/historical_v2/recovery.csv)、[汇总](results/historical_v2/summary.json)。全部 517 条获正证，正反证完整互斥。总覆盖净升约 0.00001684 个百分点。相同信号树的加速版本用时比中位 0.29579。未将新覆盖率与旧速度口径混用。
- 独立审查发现抽象检查器对一次性迭代器存在误判，已修复。全部原始矩形试验重跑一致，详见 [失效记录](FAILURES.md)。双预算几何、秩与局部误差继续审查。
- 归档 [完整提示词和最高研究原则](configs/GOAL_ORIGINAL.txt)。[长度与词表试验](configs/SCALE.md) 已在求值前指定。历史拟合的异质性预测单独冻结，前瞻队列由本轮统一管理，训练尚未启动。

## B–D 第二轮　2026-12-22 07:24–07:42

- [S1–S3](scale/THEORY.md) 证明用共同正比例转移注意力峰值，逐方向用排序代替强制命中 DP。二元秩分区付边界的容量可精确化为两价背包。未知预算的期望比 $1/2$ 可取等，熟知背包技巧及先例见 [独立审稿](verification/scale_review/README.md)。标志位的准确语义是是否**已指定**一次命中。额外的 [逐实例流和等密度定理](verification/scale_review/ONLINE.md) 与 [分轴稀疏极值](verification/geometry_review/MATCHING_VECTOR.md) 的独立结论正在交叉复核。
- [小域二次核对](results/scale_small_coarse.json) 检查 240 个模型和 834,000 个输入。82,560 个秩、方向和根极值与全枚举、独立 DP 及整根直接排序完全一致，另有 15,807 个指数边界和 8,194 个切分预算点。保留 [首次输出](results/scale_small.json)。全域直接正证 53,398，使用自然顺序秩 60,304，单位置风险顺序 63,767，两者在这些小模型上 F4 和 F3 均同判。
- `python -B -m experiments.fp_certification.phase3e2.scale.bench --workers 6` 启动预先指定的 50 模型压力测试，结果在 `results/scale_v1`。指定长度较长时单位置排序表现弱于自然排序，保留负结果。五 token 同图全域 F0 独立复核单独运行。未对真实长序列样本声称全域真值。
- [全序选择的困难性](scale/ORDER.md) 将带自环图映为长度 3 单头模型。区分具有可变宽度和精度的族与有限 binary32。实现和独立审查继续。
- 旧 655 个触发组的 [同组信号消融](numerics/results/isolation.json.gz) 确认 N 相对 H 独有 32 项。在三组固定系数对照中单独优化分母乘子有下界改善，无判定翻转。此前训练集的预测模型已在 [heterogeneity](heterogeneity/) 冻结，旧模型从未记作新前瞻。

## B–D 第三轮　2026-12-22 07:42–08:02

- `scale.bench` 和 `scale.summary --full --save` 在 [固定五形状](results/scale_v1/summary.json) 共 50 份真实模型上通过。自然序相对粗组每份超过 0.1 个百分点，强度按位宽和长度分别列。单位置排序在大词表上远逊自然序。自然序联合相对同分区分离在 20-64 的 10/10 模型转正，净约 0.003651 个百分点。该图用新的 S1 放宽，不能归因给旧 F4 原假设。
- [最优排序的困难性](scale/ORDER.md) 候选和 [预算 C1–C3](scale/CHAIN.md) 通过图构造、小域、动态程序和独立审查。`verification.graph --workers 6 --save` 生成 [1,119 个二进制构造及 83,146 个超图](results/order_checks.json)。`verification.chain --save` 生成 [任意阶联合预算核验](results/chain.json)。已定位链补全、移位拟阵和背包算法等直接先例，见 [独立审查](verification/scale_review/)。主张限定在模型实现、可检验结构和推广，原则上不宣称首创。
- `verification.choice_small --workers 6 --save` [小域实测](results/choice_small.json)，834,000 个输入，17,220 项证据变异拒收。`scale.chosen --workers 5` [全体优化输出](results/choice_v1/) 完成，50/50 通过重建。自然序、相容链、孤立符号剥离和逐根选优同费证据比较。4-64 的十个案例中每个有取舍的根都达到理论上界，5-64 新选择从 99.114% 升到约 99.689%。另行重算所有摘要及 K=4、5 逐项反例交集。
- [独立优化穷举](exhaustive/GRAPH.md) 已在 183 个旧 4-64 及预定 10 个 5-64 上跑完首轮，旧失败 ID 全体一致。5-64 总域 10,737,418,240，直接整数严格真 10,729,579,370，目标并列 8 项，真正落败 7,838,862 项。F0 有序硬件与直接 MPFR 重放正在交叉核对。全域 F0 不参与搜证。
- [旧 F3 预判](numerics/results/pre_f4.lock.json) 及 [结构异质性](heterogeneity/freeze.json) 分别冻结。统一前瞻未开始。下一次迭代开发低成本双向 S1 证据，目标准确集合和同语义穷举比较，另含冻结后新模型全部子题。

## D–E　2026-12-22 08:02–08:43

- [稀疏补集](fast/SOUNDNESS.md) 已完成。三条消融为逐对误差、分列误差和分列加全体对手筛选，保留完整有序残余判定。每种运行 342 个小模型、1,298,772 个输入，含 26,925 个目标并列。三条路径与整数图逐输入一致；有无筛选及独立单翻译单位的列式证据完全相同。[边界复核](verification/sparse_review/) 覆盖终端、对手、指数、反证和恶意输入。两次工程试跑和源版本在 `results/fast_pilot_v1`、`results/fast_pilot_v2`，引用的上游脚本由原快照与后续锁覆盖。
- [SPEED](configs/SPEED.md) 固定同核同模型同输出口径并于 08:25:30 UTC 开始。[配对档案](results/paired_v1/) 中 183 个四位模型完成，两侧计数及全部失败 ID 一致。官方 151 个的预编译配对比中位 0.32038，旧 32 个为 0.30781。两者都完整写盘并重建，F0 只扫一次。单次单核编译 2.377 和 2.381 秒。十个 K5 继续同核验证。
- [CHOICE 审计](verification/scale_review/choice_results/README.md) 已核 50 个模型、1,308,680 个非零低位数的根，重复求证与原始包逐字节相同，13,622 个目标样本的两套整数图一致。每种形状相对同核自然序的平均改进都超过 0.1 个百分点，共 40/50 个达此门槛。5-64 仍有 25,606,052 个正确输入未获这个受限系统的整组证据。另有 10 份 5-64 模型的两套全扫描证据 [逐项一致](exhaustive/results/agreement.json)。
- [前瞻协议](configs/PROSPECTIVE.md) 在 3 份旧四位（含 1185 和 1951）、各一份旧五位和十位完整试跑、及统计接口验证后冻结。`python -B -m experiments.fp_certification.phase3e2.trial.freeze --create` 在训练前重新核验原始成果。[本地锁](configs/PROSPECTIVE.lock.json) SHA-256 为 49f8b9f840d29ad973b19faf17292a426879d81b78ac7a59df9bb42db12fee47。绑定 291 个来源，包含 Phase 3E.2 顶层及各数值、验证、脚本目录一级程序清单。**不得修改锁定文件或在这些一级目录下新建程序**。仅可新增独立分析子目录及未列入清单的说明。已保留 [提示词](configs/GOAL_ORIGINAL.txt)。
- 08:43 UTC 按锁定方案开始 `trial.training --workers 4`，随后以 `--audit` 对每个输入和预测重建。96 个 4-64、32 个 5-64、32 个 10-64、32 个 20-64、16 个 10-128。四种派生流无冲突，共 208 个新种子。程序口径 `python -B -m experiments.fp_certification.phase3e2.trial.schedule --workers 8`，核验后 `trial.metrics --before-timing`，另按同核一次性 `trial.timing` 和 `trial.metrics`。尚未到收尾，不能进入 3F。

## E 与后续理论　2026-12-22 08:44–09:05

- 两次独立运行均返回 TRAIN 208 0。所有首训成功，没有重训。`trial.schedule --workers 8` 于 08:50:07 UTC 启动。09:05 主 4-64 已完成 44/96，未见隔离；其他形状尚在队列。仅看运行状态，不依中间主结果改方案、选择样本或评价口径。
- `python -B -m experiments.fp_certification.phase3e2.analysis.paired_report --save` 对 [193 份计时证据](results/paired_v1/summary.json) 逐模型复核 ID、图、源和两个同字节证书，全部同集。旧四位的已编译全流程用时比中位 0.319457，按每次计入同一份冷编成本推算为 0.684728。旧五位中位 0.008372 和 0.025992。每一对都优于 20% 目标。此前 shape 5 的全域扫描和更慢校验均只作账目核对。详见 [宽度和词表的同集成本](speed_width/README.md)。16、32 词时穷举依然更快，48、64 词时该机的证据更快。宽度扩充是保持原函数的补零控制，允许两边都消去零维后 warm 比为 0.3452。
- [信息权限和最坏保证](information/THEORY.md) 独立于主前瞻。以每次付费二分能返回的障碍信息量为变量，建立同形根、稀疏障碍的确定性已知预算精确式 I2、未知停止 I3 及 [二元锐比 9/10](information/HALVING.md)。[任意 L 的锐界](information/review/GENERAL.md) 进一步推广。私有随机与事后选择位置的量词不同，见 [单障碍递推](information/PRIVATE.md)。[有限校验](information/checks.json) 含 44,952 个独立博弈状态、141,251 个形状和 701,394 次实际停止预算。新增适用性对照只在独立的 [information](information/DEPLOY.md) 路线内执行，不加入主 208 份确认。

## E 和附加 D　2026-12-22 09:05–09:20

- 主 208 项继续，09:20 已有 76 个 4-64 完成，未见隔离。内存可用量有波动，冻结调度器在不满 3 GiB 时自动暂停接纳新进程，不影响计费或在途任务。不要从中间效果改变原试验。
- `information.study` 生成全部 183 个历史模型的 5 种在线策略、两种完整块尺寸的无标签决策轨迹。[初次重放](information/replay.py) 按记录完整检查分区、增量、终态和真实交集，但不能单独证明策略身份。[独立复核器](information/referee/policy.py) 能拒绝把另一种合法树重签为给定策略，已对 [全部 366 套历史日志](information/policy_history/receipt.json) 从权重逐步复核。详见 [信息权限实验](information/DEPLOY.md)。每种形状只计完整块，不能把遗漏尾段当通过。
- 新 [末级和提前终止包含定理](guard/THEORY.md) 关注原 signal 和 middle 的逐输入保证。独立补充实验将锁定更多未见模型，在此之前不开启补充训练。补充不读取主 208 份实验权重或其中间结果，也不并入主确认统计。

## E 与独立复核　2026-12-22 09:20–10:37

- 主 208 份全部训练、无标签预测和覆盖核验已闭合，`MEASURED 208 208`，按冻结程序生成 [计时前汇总](results/confirm_v1/before_timing/summary.json)。[3E.2 同核盲测](trial/timing.py) 仍在执行，96 份四位已各三次，五位 32 份逐一执行中。最后将自动运行主 `trial.metrics`。同一 291 文件锁保持生效。
- 主可核示例。96 份 4-64 旧 signal-H 漏 69，新 frontier 仍漏 1 个正确项，另两个为负输入未判。双向 S1 稀疏证据完全匹配。原四分区 2,468,480 次调用中 F3/F4 实际净增零。[独立数值复核](analysis/review_numeric/README.md) 和 [独立三例](analysis/corner/outcomes.json) 均已完成。[P7](analysis/review_prediction/README.md) 全部统计通过预定条件，但不能声称比恒零基线在多数稀有目标模型上更准。五位 32 份同秩预算比自然序平均多证 0.493421 个百分点。[全部 208 模型的独立结构核验](analysis/review_rank/README.md) 已重建每个末符号的方向表、密封试验和短域失败集合，含 54,964 个后验样本。
- [信息权限补充锁](information/additional.lock.json) 于 09:32 UTC 固定 32 份不同的 4-64。全部首次训练与独立重放完成。8×8 中 32/32 个 Symbol 花费切口更少，但 95% 区间上侧超过 0.8，强门槛未达。G1 中点树新增 5,838 项（5,836 多例），信号树零净增。见 [组费汇总](information/new32/summary.json)、[保留原证据](information/new32/guards.json)。[旧 183 例](guard/history_v1/guards.json) 中 G1 分别在 middle 和 signal 上新增 31,345 与 19 项。I5–I7 见 [密集首段](information/DENSE.md) 和 [任意密度缩放](information/RATE.md)。[分布与序支配的独立审稿](distribution/review/README.md) 已给出直接先例、等号和量词更正。
- [双列格点读出](rounding/THEORY.md) 初版未恰当处理加零，仍保守但不支配旧前缀，已修复并保留反例。联合误差分析见 [条件分母与投影](rounding/CONDITIONAL.md)。额外数值开发集首批因缺少 NumPy 名称在封存后检查失败，保留于 `rounding/development`；修正版 [全部 193 份](rounding/development_v2/summary.json) 完成。仅在固定峰值范围内，3 个纯正确旧判据未过的组得到新证，均为单轴。可变峰值组另列。
- [数值补充锁](rounding/registered.json) SHA-256 f7c7210d08810a6677c70dd7f6ef9c13913d6b6f4cc08f1e7ca5700c98f77ff9，10:25 UTC 以后独立训练 32 个新 5-64，执行中，完成后自动 --audit 和 `rounding.report --new --save`。主或补充冻结程序不得更改。
- 完整报告待所有时钟闭合。最终要复查 [仪表页源码](analysis/atlas.py) 的数据绑定、生成和回归测试，`distribution.evaluate --mode confirm --save` 在主计时报告完成后运行。材料严格止于 3E.2，未开启 3F。

## E 之后的理论和交叉验证　2026-12-22 10:38–10:48

- [任意密度的下界与最浅层优先算法](information/RATE.md) 和 [独立加强](information/rate_review/STRENGTHENED.md) 指明按费可获反馈、稀疏或密集两种情形的不同保证。二元等分的最坏**未证量**倍率上界小于 1.758，未证最优；稀疏时二元最坏**新增收益**比 9/10 是锐界。二者分母和适用域不同。
- [完整独立秩审计](analysis/review_rank/README.md) 重算 208 份的 14,336 个查询行，核验 54,964 条封存样本和 31,371,789 个短域非正项。3,399,248 个非零低位数的根中，满档有 3,363,374 个达到上界。原四位 96 份计时均完成，五位正在进行。已完成的各队列**不能**在之后改作独立新实验。
- [参数扰动](perturb/THEORY.md) 引入固定输出层表的可变化行数，用活跃对手 Pareto DP 获得每个输入最早失去严格保证的行数。初次合成试跑的标签误用和上端点 min 方向均修正，初版没有真实模型结论。48 份小图全域表及 [独立检查](perturb/review/) 通过。 [单独锁](perturb/frozen.json) SHA-256 c6b2634ee86c5b0b7a796f122c5eabe02f45beb96afb73951e49816c13a0f8cc。重建已见 193 份及分别补训 16 份四位和五位模型，10:48 UTC 开始。由此新训练的统计区块为主 208、信息 32、数值 32、扰动 32，不合并成大总体。补充的所有版本、冻结文件、成立与失败条件保留。

## E 与追加的数值研究　10:51–11:10 UTC

- 32 份 [数值补充复核](rounding/test5/summary.json) 全部闭合并按权重重建。固定峰值 479 组、102 组全对。原对照 81 组，aggregate0 仍 81，aggregate16 为 93，aggregate31 为 98。17 组新增全部只有一个自由位置。没有从平局排除或同余格单独得到新的整组。另一个预设消融 span31 通过 99 组。独立五位试验 34,359,738,368 个模型输入对，原图 53,809,372 项严格落败另 12 项目标并列，所有初始稀疏证据通过全域 ID 核对。
- 扰动研究的 [历史 193](perturb/history/summary.json) 和 [新 32](perturb/extra/summary.json) 都已完成且独立重放。原汇总器对空候选集错误要求两个不存在的零字段。原始锁、程序及结果不动，添加 [report_v2](perturb/report_v2.py)，只在 band 为零时准许这两个字段缺席，同时仍核验全部阈值、原始封条和见证。新 16 份五位的相邻码半径 1 与 8，全部行可改时有 30 与 196 个严格正点分别失去逐点全称保证。见 [独立审稿](perturb/review/README.md)。
- 在已见数值补充 32 份上追查余下四个全对组。首次尝试把逐坐标真实可达值作为点积输入，发现计算这些值本身可能需要遍历所有输入，这只作诊断。转为 [后缀精确极值与价格例外](residue/THEORY.md)。有序加法链逆像至多三个平台，独立核验器只看端点。例外按价格筛选，重算局部投影，至少保留一列不用实际值。R5 比旧 aggregate31 另证三组、388 项，均为两个自由位置，后一组占 380 项。交叉检查旧逐步法也能证明相同三组。R4 对同一批共同可证组的最少投影量由 3,886 列降到 3,775 列，并非这三组通过的唯一原因。全部 [开发组](residue/development/summary.json) 重算完毕。
- 上述数值补充的 32 份在新 R4/R5 路线上一律算开发。[重新评估方案](residue/PROTOCOL.md) 将给全部新种子相同的预算曲线，上限按每对手计。前 4 个锁的定义、阈值、检验和结论不变。耗时主对照仍在独占逻辑核 2 交错运行。

## F　独立审查与追加检验　11:10–11:56 UTC

- 11:13 UTC 在 12 个小图 1,552 点、R4 压力表和 32 份 [开发全重算](residue/development/) 后，用 [新锁](residue/registered.json) `88366c6ad37486e1f7cd7e0c10164ff434befe4ed3913fc4f54d84636572cf24` 绑定 64 个新的五位模型。全部原控制和新 R4/R5 在封存后再整域核查。11:56 已有 54 个完成首轮，部分困难模型用时较长。未以中止预算替代完整范围。[独立审稿](residue/review/SUFFIX.md) 包含短证据逆像、全路径小域、反例和相邻先例。
- 11:22 [主报告数据](results/confirm_v1/report/summary.json) 闭合。[三项独立检验](analysis/review_timing/README.md) 从旧树和计时原始记录逐条重构，320 对同一失败 ID 全部一致，两个时间主端点 96/96，5-64 覆盖超过 0.1 的为 31/32。交互对照 `analysis.atlas_test` 最终版完成 153 个视图和状态检查。[全部形状的集合交集](distribution/confirm/) 显示净增也有个别损失。详见 [主队列成本与分母](analysis/PRIMARY.md)。计时前表仍保留，不以其代替最终表。
- 在同一确定性信息模型，[I8–I9](information/GAIN.md) 给密集情形二元未知停止的已证收益比。单轴任意长度与全二幂轴的统一最优比为 $1/2$，适用于未知障碍数和预算。任意正整数轴的简明保证为 $1/3$。新增 [可变阈值对手 I10](information/GROWTH.md) 与 [配对法](information/gain_review/PAIRING.md) 给 $2/5$；独立提出的 [体积法](information/gain_review/PRIME.md) 已提到 $8/19$，形状子类见 [T1](information/gain_review/TERNARY.md)。不推断这些策略对任一特定模型逐输入包含或墙钟更快。
- 11:30 [配对原锁](pairing/registered.json) 固定 32 个四位。Windows 下 NumPy 的 uint32 曲线按默认宽度积分出现回绕，76001 在动作封存后由断言拒绝，保留 [失败原件](pairing/new32/76001/unclosed.json)。已排查该求和不涉及旧信息队列和主试验。11:33 用 [更正锁](pairing/corrected.lock.json) `96b045f21f4c6024d531a3ca96b36dbdd1307d41bf7bab93d3f4672e06358865` 绑定两种精确整数积分、复用首训权重的 [完整重做](pairing/restored/) 和 [新独立复核](pairing/validation/)。两批各 32 份，全域标签与独立重放均完成。保留 17 个已训种子及其每一条动作，另 15 个原种子首次训练。更正队列 32 份中不重复计费为 49 个模型。
- 在 [I11–I12](information/WEIGHTED.md) 中，若每步能提议一根轴的所有单符号类，可对未过根带任意非负权、形状不等的情形给逐预算精确最坏式。独立 [带权审稿](information/weighted_review/README.md) 对 3,601,611 个单轴全提示的条件预算对验证取等，另查 1,324,593 个条件预算对的上界。V 和 W 的最后 [16 份独立模型](weighted_trial/validation/) 在 11:52 UTC [冻结](weighted_trial/registered.json) `edfa2a609cd47bb8e381b1757b5b696c6aeb3e3e1c8d0af2b45a91d9644c88cb` 后首次训练、全量核验。带权规则改变交付先后，终态无增益。V 对大多数模型反而需要更多切口。新增数学工作只作证明审查及成果归档，不再根据效果追加种子。
- 复核 [Agudelo 等正文转载](https://www.academia.edu/118054865/On_the_characterization_of_digraphs_with_given_rank) 后更新先例边界。[反对称罚项](capacity/ASYMMETRY.md) 通过保留矩阵交叉区块的全距离进一步加强，给出排除过大罚系数的四循环族。

## F　2026-12-22 11:56–12:19 UTC

- 64 份新增五位全部首次训练、证据生成及独立重放完成。两轮均含 64 份无缺失。[统一成本表](residue/test/summary.json) 与 [独立二分极值审核](analysis/suffix_audit.json) 一致。固定 24 列上限与旧条件组合比较，3 个双轴组、1,073 项，31 列时 4 组、1,117 项。逐步核也能通过上述两档的这些组，整链的独立节省见 [逐档结果](residue/FINDINGS.md)。两组单轴未解决。改用更充分的完整稀疏证明后它们仍能得到实际身份，并未记入局部方法成功。
- [匿名重建](analysis/anonymous.json) 对 279 个四位模型从原始 NPZ 同时复现前沿和稀疏符号证明，逐份未压缩内容完全一致，运行过程禁止额外 Python 文件和进程调用。另有 [独立配对计时](analysis/review_timing/README.md) 的 320 对记录、31,371,789 个失败或最高并列 ID 和所有主检验复算。
- [八批账目](analysis/cohorts.json) 的 448 份规范权重、训练输入、日志和 1,792 条派生流均通过检查。368 份模型具有全域参照，158,376,919,040 是工作量。跨批检查器试跑时假设两种长度失败数组都叫 `fail.npy`，五位实际为 `failed.npy.gz`。按封存格式补充分支和原始摘要断言，重新验完所有数据。原件未动。
- [非对称复核](capacity/asym_review/README.md) 证实软权矩阵分块估计并进一步求得秩 2 至 5 的二值最佳系数，核对补秩与小秩计算证明。对高秩的进一步结果见 [LARGE](capacity/asym_review/LARGE.md)。没有把低秩有限枚举外推为高秩极值。
- 完成 [原件及各锁](logs/validation_sources.json) 11 项、[主结果](logs/validation_main.json) 8 项、[补充结果](logs/validation_other.json) 13 项、[数学核验](logs/validation_math.json) 8 项与 [最终复核](logs/validation_final.json) 3 项，共 43 项复核入口，退出码全部 0。全域计时结果与前瞻统计已复算，未对原样本再测时筛选。阶段结论按 [研究报告](FINAL_REPORT.md) 分级，另附 [未解问题](OPEN_PROBLEMS.md) 与 [优先权说明](ORIGINALITY.md)。本记录的 F 是 3E.2 内部整合步骤，外部 Phase 3F 未启动。

- 12:21 UTC，`analysis/headlines.py` 从原始 3E 漏证表、诊断表和恢复表逐键核对，复算三条主结果、所有形状的净增、两个后缀列预算和新队列总数。448 份规范签名全部不同。为保持几何审稿的来源逐字节可复算，原 PROOFS 第 1–4 节已恢复至审稿摘要，新第 5–6 节另存 [可计算性与在线信息](CAPACITY_LINKS.md)。16 个几何审阅输入的摘要已再核对。

- 12:24 UTC，最后复算双轴极值、共享预算及扰动核对，审阅输入和数值回执均一致。再次检查原快照、3E 原发布和 8 份前瞻锁均通过。汇总以八队列分栏，448 个首训之中 208 个用于三项主检验的预定主试验，不能把补充样本当成额外主样本。后续目录清单只排除自身与解释器缓存。结题停在 Phase 3E.2，未经明确授权不进入下一阶段。
