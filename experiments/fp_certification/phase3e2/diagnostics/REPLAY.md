# 逐例证据复查

**用途。** 只复查旧信号策略中已知的 517 个漏证正项及其同组输入。先根据真值筛选终端，所得曲线、反例、逐例最优路径和最早通过切点都不能输入部署算法。冻结的大域结果不变。

## 1　输入与复算

在项目根目录，使用能运行 3C、3D.2 和 3E 的 Python 环境。以下命令检查已有文件，不覆盖历史回执。

```powershell
python -B -m unittest discover -s experiments/fp_certification/phase3e2/diagnostics -t . -p "test_*.py"
python -B -m experiments.fp_certification.phase3e2.diagnostics.report
python -B -m experiments.fp_certification.phase3e2.diagnostics.frontiers
python -B -m experiments.fp_certification.phase3e2.diagnostics.challenges
python -B -m experiments.fp_certification.phase3e2.diagnostics.review_matching
```

[输入校验](frozen.py)核对 [3E 发布清单](../../phase3e/release.json)、[3D.2 冻结文件](../../phase3d2/freeze.json)和[原漏证表](../../phase3e/report/missed_inputs.csv)，核对使用到的模型来源、分组账本和失败 ID。复算 [原始轨迹](results/diagnosis.json.gz)时必须指定新文件，可选 `--workers 1` 至 `4`。指定 `--seeds` 仅用于子集复查。下例使用完整数据。

```powershell
python -B -m experiments.fp_certification.phase3e2.diagnostics.diagnose --workers 3 --dest experiments/fp_certification/phase3e2/diagnostics/repeat.json.gz
```

期望解压字节的 SHA-256 为 `3639924c94e5528e39bfb4e69d53397a7844dd4d06a34d225affa826fa96f2e5`。压缩库不同可能改变压缩后的摘要。`report` 从存档重建四张表、统计和几何轨迹，检查 CSV 逐字节相同、数据库逐值相同，并与[双轴证书](../capacity/results/postcheck.json)核对 478 个键。`report --write --out` 可指定一个空目录导出副本。`report` 输出的 `H_singleton` 只以单例通过图作上界，真实组判据的曲线必须看 `frontiers`。

## 2　数据联结与判据

| 文件 | 键和解释 |
|---|---|
| [misses.csv](results/misses.csv) | 517 行，键 `cohort,seed,input_id`。`input_id` 是 `t0,t1,t2,t3` 按 64 进制 C 顺序编码。`target` 为最大 token，`rival` 为 FP32 的最强竞争类，`margin` 是严格有理数。实数图上下界单位为 $10^{-12}$。 |
| [groups.csv](results/groups.csv) | 158 行，`group_key` 为队列、种子与终端记录号组合。各轴成员、真值、投影最坏点与未投影最坏点均单列。`F3_signal_arg` 和 `F3_loss_arg` 为分离极值的取值点。 |
| [members.csv](results/members.csv) | 1,016 行，键 `cohort,seed,id`。含 499 个 FP32 非正例。按 `group_key` 和 `id` 联结可复查同组反例与真实竞争类。 |
| [signed_errors.csv](results/signed_errors.csv) | 568 行，键为每个漏项的键再加 `rival`。每项取最强实际竞争类、未投影 F4 单例最弱类和组投影最弱类，去重。 |
| [failures.sqlite3](results/failures.sqlite3) | 同名四表和 `counterexample` 视图。分数和过大整数用文本存储，向量和列表用 JSON。用 `fractions.Fraction` 读取分数，不能直接转为 SQL 实数。 |
| [diagnosis.json.gz](results/diagnosis.json.gz) | `models[].groups[].path` 给出从初始积到最终叶的每一步，`continuation` 为追加的旧信号切分，`member_evidence` 包含所有成员。`models[].inputs[]` 给出漏项的详细有理证据。 |

- 位置与记录编号从零起。`middle_accepted` 是另一棵旧树的对照状态。`blocker_id` 选最少差异坐标的同组反例，平局按更小裕量和字典序。`F4_group_blocker` 则直接来自投影界的极小点。二者可异。`pure_hits` 是命中全部同组反例的坐标集。`largest_pure_size` 按真值计算。
- `ticks44` 以 $2^{-44}$、`ticks40` 以 $2^{-40}$、`floor80` 以 $2^{-80}$ 为单位。F4 按加权方向检查下界至少 16 个 44 位单位，信号门槛为 $-2^{-12}$。旧 H 在门内对未过 F4 的各类要求加权下界严格为正。加权证据与实际未加权裕量的数值不宜直接比较。
- `point_first_success` 按 F4、H、P0、P31 逐级累计。`point_min_prefix` 是所有未决类都通过时最小的共同切点，仅作诊断。`*_isolation_depth` 对应任意坐标子集二分的单项目标，`*_continued_depth` 只沿共同的原信号决策路径。空字段表示不适用、未触发或在指定搜索内未通过，深度 0 表示原叶即可通过。
- [geometry.json](results/geometry.json)按真值、F4 与 H 单例图记录拐角和选角见证。[frontiers.json](results/frontiers.json)改用真实组级判据。两个文件的箱内收益均按成员数计，树费用按额外二分节点计。

## 3　有符号误差的逐项验收

对同一条输入固定 $m,j$，设 $\Delta=U_m-U_j$，$V_i,r,h_i$ 均为图 F 前部已舍入的数，$D$ 为实际舍入求和分母。记 $O$ 为投影矩阵，$B=\sum_i h_i V_i O\Delta$。将这些已舍入值视作精确有理数，设 $\hat p_i=\operatorname{RN}(h_i/D)$、$T_i=\operatorname{RN}(\hat p_i V_i)$，$\hat z,\hat o,\hat y,F_m,F_j$ 为图 F 后续实际结果。表中 `center` 为 $r\Delta+B/D$，另七项依次是

$$
\begin{aligned}
 e_{\rm divide}&=\sum_i(\hat p_i-h_i/D)V_iO\Delta,\\
 e_{\rm value\ products}&=\sum_i(T_i-\hat p_i V_i)O\Delta,\\
 e_{\rm value\ adds}&=(\hat z-\sum_i T_i)O\Delta,\\
 e_{\rm output\ projection}&=(\hat o-\hat zO)\Delta,\\
 e_{\rm residual}&=(\hat y-r-\hat o)\Delta,\\
 e_{\rm readout\ m}&=F_m-\hat yU_m,\\
 e_{\rm readout\ j}&=-(F_j-\hat yU_j).
\end{aligned}
$$

消项后恰有 `center` 加上述七项等于 `sum_exact`，即 $F_m-F_j$。`denominator` 记录额外对照 $B(1/D-1/\sum_i h_i)$，当前中心已含该效应，求和不得重复加入。`largest` 标识七项中绝对值最大项。误差可彼此抵消，该标识无法给出唯一因果解释。此分解以实际前部输出为条件，不识别真实指数、打分前端与实数图差异的细分来源。

## 4　只读查询

在 [数据库](results/failures.sqlite3) 的只读连接中执行。第一项给出三类障碍与单例首次通过层级，第二项计数应为 485，第三项恰有两个不同种子的例外。

```sql
SELECT cause, point_first_success, COUNT(*) AS n
FROM misses GROUP BY cause, point_first_success ORDER BY cause, point_first_success;

SELECT COUNT(*) FROM counterexample;

SELECT cohort, seed, input_id, t0, t1, t2, t3, margin, real_lower_1e12, real_upper_1e12
FROM misses WHERE real_sign = '-' ORDER BY seed;
```

真实前向与实数区间只能用于复核。[判据代码](prefix.py)只接收隐藏向量区间、两列读出和切点。它未自行证明传入区间覆盖实际隐藏向量，该前提由原 H 包络和既有算术图提供。任何其他运行图需重新验证这一前提。
