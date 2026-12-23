# Phase 3E.2　正矩形预算、可达性与未知停止位置

[理论](THEORY.md) · [不可撤回证书和黑箱](PREFIX.md) · [非对称零对角秩界](RANK.md) · [原始文献](LITERATURE.md) · [交叉审查](CROSS_REVIEW.md) · [研究记录](PROGRESS.md)

**适用范围。** 这里的 $C_G(k)$ 是统一能力 $C^*(\theta,D,V,B)$ 的一个受限实例。固定历史剩余分区、目标、末位、已舍入的最大注意力分数分支、投影 F4 局部整数表和计数测度。预算只计互斥正矩形数。对单元内部可任取非空轴子集。不能跨单元合并，未证部分仍须可枚举或有独立补集描述。构表、取证、二分窗口、序列化、独立检查和墙钟都另计。二分支付见 [FERRERS](../diagnostics/FERRERS.md)。下文全部 183 个模型是历史资料，含先看过的 3 个开发模型和旧协议曾标为 prospective 的 32 个模型。

## 主要结论

- 固定表下，F4 接受一个矩形，当且仅当它的每个格子都通过同一 F4 单点判据。完全放开正矩形数后，只能达到这张表的正支撑。若加入会按子域改变误差界的验证器，必须重新论证。
- 行邻域嵌套时，精确前沿可化为二维超体积子集选择。任意关系先分解为行链。按每列接触的最多链数 $\lambda$，分链下界 $L$ 满足 $L(k)\le C_G(k)\le L(\lambda k)$，且 $L(k)\ge C_G(k)/\lambda$。空图单列。非空连通分量均为链时，对任意预算都精确。
- 已有全表、停止位置未知、证书不能撤回时，三层以内的正乘积测度问题有最坏确定性保证 $\cos(\pi/7)$。只见通过位且不知道得分表时，即使每张表只有一个正格，也可能需要对整张关系做单点搜索。这两个结论适用的信息权限不同。
- 对非对称零对角二值矩阵给出实秩约束下的精确最大密度、等号形状和反对称惩罚。对称情形的极值、任意层次的贪心 $3/4$ 保证、二维超体积优化与区间刺点凹性都有明确先例或直接归约，详见[文献核对](LITERATURE.md)。

## 历史 183 个模型的条件检验

[回顾汇总](results/retrospective/summary.json) 单列开发样本、其余官方模型、全部官方模型、旧训练模型和总计。脚本只从旧工件载入冻结几何与权重，重建 44 位表，按模型对候选关系取摘要，随后才读 F0 失败集与低裕量集合核对。搜证阶段没有使用真实标签。摘要绑定保证可复查，不能把这项已开发过的回顾实验改称前瞻盲测。

| 自由轴数 | 分区单元 | 输入 | F4 支撑 | 覆盖全部支撑所用正矩形 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 296,181 | 296,181 | 13,295 | 13,295 |
| 1 | 572,140 | 1,681,503 | 122,350 | 63,279 |
| 2 | 36,397 | 813,878 | 309,838 | 13,579 |
| 合计 | 904,718 | 2,791,562 | 445,483 | 90,153 |

- 双自由轴单元中，全空 25,233 个，全正 2,203 个，有正有未证 8,961 个。36,390 个是单链或空图，36,388 个还是至多三层。混合图中 1,757 个在多个竞争类上仍需比较，行邻域却嵌套。由此可见，仅按活跃竞争类个数判断可压缩性会低估可能性。
- 有序上下包络仅凭两侧得分即可恢复 36,342 个单元的精确掩码，混合图中为 8,929 个。剩下 55 个单元共 98 个不确定格。少量不确定格仍可在固定预算下改变一整条带的价值，[理论第 4 节](THEORY.md) 给出反例和修正界。回顾实验另对全部单元运行精确位集扫描交叉核验。
- [几何复核](results/geometry.json) 中，36,395 个单元为空图或各连通分量均为链。另两个均为官方模型的 $4\times4$ 表，具有诱导五点路径。用 [geometry.py](geometry.py) 枚举所有正子矩形和互斥状态。种子 27584 的第 10369 号单元有 65 个合法动作，曲线为 $(0,6,10,11,12)$。种子 28090 的第 3548 号单元有 113 个动作，曲线为 $(0,9,12,14)$。编号从 0 开始。两例中分链曲线均等于无约束曲线。这不能推广到其他非链表。
- 下表每个 $k$ 都独立施加于每个双自由轴单元。第一行来自精确最优值之和，第二行使用同一不可撤回次序的不同前缀。单元内部的最坏最优前缀比为 $11/12$，36 个单元存在预算冲突。单链非空样本的朴素贪心最低比为 $19/21$。这两个比值都不是总量比值。

| 每个单元至多用 $k$ 份正矩形 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: |
| 已知停止位置 | 302,003 | 309,713 | 309,835 | 309,838 |
| 采用同一次序 | 301,974 | 309,703 | 309,835 | 309,838 |

## 继承旧证据后新增了什么

历史剩余域共有 445,820 个 F0 严格正项。固定表 F4 支撑有 445,483 个，少 337 个，均为低裕量。原 signal 加 H 已覆盖 445,303 个，其中 298 个在固定表 F4 支撑外。保留这些证据，在旧未证终端中补入 478 个 F4 正项，合计 445,781 个，仍漏 39 个。新增覆盖中 7 个属于低裕量。原先全部 517 个漏证的其他修复见[逐例诊断](../diagnostics/)。

[终端独立核查](results/postcheck.json) 扫描 2,085,680 个未证终端，其中 74,554 个非单点。128 个终端有新增量，均为嵌套关系，其中 83 个终端仍有两个自由轴。131 个互斥新矩形中有 66 个单点，另 65 个合计覆盖 412 个输入。每个正矩形均从权重重新运行未投影的 3C 局部界，验证了 63 个竞争类的方向下界、父域包含和不重复计数。随后比对 F0，未见误收。新增量全部来自官方组 151 个模型中的 33 个，旧训练组 32 个模型的新增量为零。不能从官方样本推断新模型的平均收益。

回顾调查在 4 个工作进程下总墙钟约 208.75 秒，独立终端复核约 13.09 秒。前者含重建、两套求解、汇总和事后校验，后者复用已存的历史掩码与树。这组时间不构成同覆盖端到端提速实验。

## 可供新权重使用的接口

- [frontier.solve(A, B, threshold=16, budget=None)](frontier.py) 接收两张等列数的整数表，每列一个竞争类，已将固定位置贡献加到一侧。返回 `rows` 位掩码、`positive` 和 `unproved` 的行列索引列表、分链下界 `lower`、上界 `upper`、`support` 及 `covered`。省略预算时覆盖全部 F4 正项。有限预算时，未证集合也包含暂未发证的正项。
- [frontier.classify](frontier.py) 的参数是 `cell, edge, threshold=16, budget=None`。单元为四元组 `(root, axes, identifiers, m)`。`axes` 为四个位置的 token 选项，`identifiers` 对应 `edge` 行号。末位和目标出现位置固定，至多两轴有多个选项。返回的两类矩形直接使用四个 token 轴。输入模型、表、舍入图、各行号的语义和父分区合法性须由调用方独立绑定。
- [sandwich.envelope](sandwich.py) 返回两侧首通过行、正支撑与容量上下界、误差传播上界。包络不重合时仍可使用下界，或转精确位集扫描。
- [sequence.stream(rows, limit=12)](sequence.py) 对每条不超过 12 层的链做精确子集动态规划，超过则改用贪心。用各链最优曲线的边际合并已选择的次序。`all_orders_exact` 表示各链精确求序，不能据此声称多链合并后的最差前缀比必为全局最优。
- [terminal.overlay(cells, edge, records, threshold=16, depth=4, keep_negative=False)](terminal.py) 接收已完整验证的旧式宽度优先树，保留所有祖先接受，包括 H。返回新增正矩形、可选的未证补集与计数。终端记录号和四个轴足以重放。预设同一 F4 表已检查所有旧单点，不支持输入未经验证的树。实际运行应使用此函数，不调用载入历史证据的 `overlay_saved`。

## 复跑

在仓库根目录，使用原有数值依赖。历史回执环境为 Python 3.12.10 和 NumPy 1.26.4。已有工件均保持只读，写新结果时请选择尚不存在的输出路径。

```powershell
python -B -m unittest experiments.fp_certification.phase3e2.capacity.test_capacity experiments.fp_certification.phase3e2.capacity.test_examples experiments.fp_certification.phase3e2.capacity.test_results -v
python -B -m experiments.fp_certification.phase3e2.capacity.geometry
python -B -m experiments.fp_certification.phase3e2.capacity.rankcheck
python -B -m experiments.fp_certification.phase3e2.capacity.survey
python -B -m experiments.fp_certification.phase3e2.capacity.survey --all --workers 4 --out experiments/fp_certification/phase3e2/capacity/replay
python -B -m experiments.fp_certification.phase3e2.capacity.postcheck --workers 4 --out experiments/fp_certification/phase3e2/capacity/replay-postcheck.json
```

`survey` 不带 `--all` 只走三个开发模型。`geometry` 与 `postcheck` 默认重放 `results/retrospective` 下的原始证据。重新生成的 `replay` 可逐模型比较 `evidence_sha256` 和 `shadow_audit`，终端重放比较 `decision_hash` 和 `totals`，不比较时间字段。`test_results` 另核对原始回执和对应程序摘要。

[秩的精确计算回执](results/rank.json) 对 $2$ 至 $5$ 阶的全部 1,052,740 个矩阵使用整数消元，核对每一阶每一秩预算的等号标号计数。另有 333,540 个整数权样本和 2,000 个较大随机样本。小域枚举和随机检验用于寻找反例，定理依据见 [RANK](RANK.md)。
