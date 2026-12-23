# Phase 3E.2　严格浮点认证的能力与资源限制

这是项目内部的研究及验证档案。范围止于 Phase 3E.2。所有旧权重、证明及已冻结结果均只读。这里不包含正式论文或投稿。

**[结题研究报告](FINAL_REPORT.md)　[交互对照](atlas.html)　[主实验](analysis/PRIMARY.md)　[补充实验](analysis/EXTENSIONS.md)　[复核与恢复](REPLAY.md)**

原信号树剩余的 517 个正确输入已全部严格恢复。对主试验首次训练的 96 份四位模型，同一规范证书的端到端时间中位节省 69.30%。五位相同秩分组上限下，选序相对自然序平均增加 0.493421 个百分点。原 0.1 个百分点目标在旧起点数学上不可达。原始 F3/F4 在新 96 份上没有判定翻转。八项判级和证明条件见 [结题报告](FINAL_REPORT.md)。

[研究任务](GOALS.md) · [完整授权提示词](configs/GOAL_ORIGINAL.txt) · [进度](PROGRESS.md) · [实验](EXPERIMENTS.md) · [失效](FAILURES.md) · [反例](COUNTEREXAMPLES.md) · [先例](LITERATURE.md) · [原创性](ORIGINALITY.md) · [未解问题](OPEN_PROBLEMS.md)

## 先读哪几份材料

| 想判断的问题 | 数学对象和证明 | 可检查结果 |
|---|---|---|
| 哪些限制来自模型、算术、分区和预算 | [认证能力定义](THEORY.md)、[有限预算变化](PROOFS.md)、[可计算性](CAPACITY_LINKS.md)、[测度比较](distribution/CAPACITY.md) | [原始快照与上限](logs/restored.json) |
| 最坏要付多少次切分 | [二维极值](MATCHING.md)、[分轴闭式](verification/geometry_review/MATCHING_VECTOR.md)、[矩阵秩界](capacity/RANK.md) | [独立审稿](verification/geometry_review/README.md) |
| 未知停止和失败反馈 | [已知预算极值及未知预算路径](information/THEORY.md)、[一般锐界](information/review/GENERAL.md)、[私有随机性](information/PRIVATE.md) | [独立审稿](information/referee/README.md)、[有限检查](information/checks.json) |
| 排序能改善多少、能否保持旧集合 | [秩分区](scale/THEORY.md)、[最优性证据](scale/CHAIN.md)、[切口计算](scale/CHAIN_NOTES.md)、[困难性](scale/ORDER.md)、[包含](distribution/ORDER.md) | [五种形状的独立复核](verification/scale_review/choice_results/README.md) |
| 旧 517 条为什么漏证 | [逐例资料库](diagnostics/README.md)、[终端预算](diagnostics/FERRERS.md)、[共享双预算](verification/geometry_review/TWO_AXES.md) | [逐条原因](diagnostics/results/misses.csv)、[新证据归属](results/historical_v2/recovery.csv) |
| 能否加速且严格达到实际正确集合 | [稀疏补集证明](fast/SOUNDNESS.md)、[末端格证明](numerics/TERMINAL.md) | [独立检查](verification/sparse_review/README.md)、[穷举基准](exhaustive/README.md)、[配对耗时](results/paired_v1/models.csv)、[表示宽度](speed_width/README.md) |
| 原 F3/F4、半 ULP、分母和表示 | [数值体系](numerics/README.md)、[谱不变反例](numerics/ROTATION.md)、[分母影响](numerics/DENOMINATOR_STATES.md) | [消融](numerics/RESULTS.md)、[方向翻转预判](numerics/GAIN_GATE.md) |
| 分组算法能否逐输入支配 | [G1/G2](guard/THEORY.md)、[有限深度](guard/review/FINITE.md)、[正矩形预算](capacity/README.md) | [原树保留试验](guard/PROTOCOL.md)、[未知预算的独立结果](verification/scale_review/ONLINE.md) |
| 开发模型为何特殊 | [训练和几何差异](heterogeneity/README.md)、[冻结预测协议](heterogeneity/PROTOCOL.md) | [预测器锁](heterogeneity/freeze.json)、[独立指标](trial/metrics.py) |

## 证据使用规则

- **严格正确**指真实目标输出严格高于每一个竞争类。最高并列不算。算法未能证明和实际模型答错分别记账。未证项永不靠事后 F0 提升认证率。
- **覆盖**只计通过证据的并集。分离与联合只能在同一组、同一算术放宽和同一阈值比较。新 S1 上的比较不能代替原始四分区的假设。切口、正矩形、查询和实际秒数是不同的成本坐标。
- **回顾**包含所有曾经可见的数据，包括 3E 当时的 32 个独立模型。**主前瞻**另行锁定 208 份首次训练，见 [方案](configs/PROSPECTIVE.md) 与 [本地锁](configs/PROSPECTIVE.lock.json)。[八队列账目](analysis/cohorts.csv) 共 448 份新权重，按各自的协议、分母和研究问题分栏。已经用于开发或软件修订的队列不再次当作盲测。
- **证明边界**是指定二进制权重、FP32、有序分开乘加、渐进下溢、最近偶和规定指数语义。证明、软件验证和统计支持分别列示。未给出操作系统、编译器或 GPU 内核的机器形式化证明。旧结果只在证据封存后进入审计。

## 快速复核

从仓库根目录运行，使用 Python 3.12、NumPy、psutil、CPU PyTorch、支持有符号 128 位整数及 GMP/MPFR 的 g++，短域优化执行还需要 AVX2 和 POPCNT。复核已有成果时不要使用创建锁或重新训练的选项。

```powershell
python -B -m experiments.fp_certification.phase3d2.lock
python -B -m experiments.fp_certification.phase3e.manifest
python -B -m experiments.fp_certification.phase3e2.trial.freeze
python -B -m experiments.fp_certification.phase3e2.scripts.restore
python -B -m experiments.fp_certification.phase3e2.scripts.rollup
python -B -m experiments.fp_certification.phase3e2.analysis.paired_report
python -B -m experiments.fp_certification.phase3e2.scale.summary --full
python -B -m experiments.fp_certification.phase3e2.numerics.check_bundle
python -B -m experiments.fp_certification.phase3e2.information.audit
```

部分复核程序给测试进程设置本机逻辑核号。跨机复核应保留原锁，在额外目录记录环境差异。切勿以替换原证据让结果看似匹配。总归档包含大量原始记录，阅读时可先从表中列出的摘要入口进入。

## 后续理论与扩大复核

| 要核对什么 | 定理与条件 | 实现和反例 |
|---|---|---|
| 密集失败反馈 | [二元锐比](information/GAIN.md) · [一般类数的变阈值对手](information/GROWTH.md) · [体积策略](information/gain_review/PRIME.md) | [独立复核](information/gain_review/README.md) · [密集策略真实结果](pairing/validation/summary.json) |
| 任意权重的可证量 | [多根单轴的全预算等式](information/WEIGHTED.md) | [显式固定障碍博弈](information/weighted_review/README.md) · [实际带权交付](weighted_trial/validation/summary.json) |
| 同一个读出隐藏态的舍入 | [双列格点](rounding/THEORY.md) · [有序后缀极值](residue/THEORY.md) | [64 模型组内增量与成本分解](residue/FINDINGS.md) · [二分反算](analysis/suffix_audit.json) |
| 码位和可改行数 | [临界失效费用 U1](perturb/THEORY.md) | [新权重](perturb/extra/summary.json) · [独立挑战](perturb/review/README.md) |
| 非对称与秩约束 | [连续加强](capacity/ASYMMETRY.md) · [二值条件](capacity/asym_review/README.md) | [高秩加强](capacity/asym_review/LARGE.md) · [有限计算](capacity/asym_review/r5.json) |
| 计数改善是否保留原输入 | [秩签名](distribution/ORDER.md) · [测度支配](distribution/CAPACITY.md) | [逐模型交集](distribution/confirm/models.csv) · [有限预算反例](analysis/review_rank/counterexamples.json) |
| 计时及真值隔离 | [计时审计](analysis/review_timing/README.md) · [口径说明](analysis/PRIMARY.md) | [匿名权重重建](analysis/anonymous.json) · [首训账目](analysis/cohorts.json) |

[目录字节清单](INVENTORY.json)覆盖本阶段工作区内的源文件、证明和归档。清单排除自身和工具缓存。请按 [复核说明](REPLAY.md) 使用只读校验路径。
