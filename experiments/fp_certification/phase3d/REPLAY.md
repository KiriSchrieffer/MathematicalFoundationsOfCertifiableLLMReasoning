# Phase 3D　复核与结果索引

[主报告](README.md) · [方法与界](METHODS.md) · [汇总数据](results/summary.json)

## 1　核对现有归档

在项目根目录使用 Python 3.12、NumPy 和 psutil。结果绑定原始权重与 [Phase 3C](../phase3c/README.md) 的检查器、全域失败集合及旧掩码，需保留相邻目录。

```powershell
python -B -m experiments.fp_certification.phase3d.summary
python -B -m unittest discover -s experiments/fp_certification -p "test_*.py"
```

第一条从归档重新计算分区、方法配对、各组成员数、实际失败集合交集与汇总摘要。第二条运行至本阶段共 55 项测试，包含实数区间的独立十进制核对、DP 与穷举对照、合成模型、定点单调性、完整细分树的成员核对及前期回归。以上不会重新执行所有 C++ 内核。全量数值重建见第 3 节。

## 2　每一层的审计材料

| 工作 | 实现与产物 | 核验重点 |
|---|---|---|
| 实数基准 | [区间表](real.py)、[DP](real_dp.py)、[细分](real_refine.py) | 128 位起步，表的指数下端为正，逐组成员守恒，非正判定有具体序列及竞争类 |
| 浮点对照 | [系数](coeff.py)、[公共表](tables.py)、[固定点比较](compare.cpp)、[运行入口](run.py) | 原图范围预检、所有端点保守计算、双次建表、重算与热态结果一致 |
| 独立核查 | [无 DP 枚举器](oracle.py)、[集合交叉](analysis.py)、[汇总审计](summary.py) | 在所选小组穷举 16,632 个方法与竞争类整数组合，并在全域检查所有接受输入与错误集合无交集 |
| 真实裕量 | [枚举](margins.cpp)、[分桶与边界核对](margins.py) | 使用与 F0 相同的分数和输出顺序，binary64 减法检查余项，按十进制阈值精确分桶 |
| 进一步细分 | [额外区间](extra.cpp)、[分层验证](extra.py) | 首次命中位置和四次二分，验证每个子集与父集、重数及所有实际失败 ID |
| 速度 | [MPFR 与选择性细分](fast.py) | 用独立指数表重算 F4 的计数与 63 个竞争类下界，完整矩阵摘要必须一致 |
| 低裕量 | [精确单点](near.py)、[末端消融](tail.py) | 严格区分先取得 F0 真值再分析的样例与不使用真值的主实验 |

每个种子都有三组关键文件，命名见下表。所有实际输出和摘要在 [results](results/)。

| 文件 | 内容 |
|---|---|
| `real-{seed}.json.gz`、`real-refine-{seed}.json.gz` | 按 [domains.py](domains.py) 与 [layout.py](layout.py) 顺序排列的 $+1,0,-1$ 判定，分别对应严格通过、未决、存在非正反例。带位数、输入域及模型摘要 |
| `paired-{seed}.json`、`groups-{seed}.npz` | 前者记录各方法时间、下界矩阵摘要、交叉计数和独立探针。后者按分区名加 F1–F4 排列，每组一个最弱加权下界整数，单位 $2^{-40}$。后缀 pop 为组大小及非空分支数 |
| `margins-{seed}.npz`、`extra-{seed}.npz` | 前者为掩码外 C 顺序 ID 与裕量桶。后者每层每条记录包含细分父组下标、前三位置下端、上端、计数、分支数、F1–F4 的下界。空组只读计数，不使用其下界 |

汇总中的计时数组依次为热态内核中位数、两次建表及复算的配对流程时间，单位秒。点估计用于开发决策。三个开发模型复用了前期诊断，因此未报告针对未知训练分布的置信结论。

## 3　隔离重跑

全量重跑还要求 g++ 支持 C++17、128 位整数与 AVX2，且能找到 GMP 与 MPFR。这里使用新的同级包名运行，避免覆盖原始结果。所有执行均在项目根目录，不需要网络。若目标包已存在，请使用新的包名。

```powershell
$batch = "experiments/fp_certification/repeat3d"
if (Test-Path -LiteralPath $batch) { throw "Choose an unused batch name." }
New-Item -ItemType Directory -Path $batch | Out-Null
Get-ChildItem -LiteralPath experiments/fp_certification/phase3d -File |
    Copy-Item -Destination $batch
python -B -m experiments.fp_certification.repeat3d.margins
foreach ($seed in 123,17194,1951) {
    python -B -m experiments.fp_certification.repeat3d.real_dp $seed
    python -B -m experiments.fp_certification.repeat3d.real_refine $seed
    python -B -m experiments.fp_certification.repeat3d.run $seed
    python -B -m experiments.fp_certification.repeat3d.extra $seed
}
python -B -m experiments.fp_certification.repeat3d.fast
python -B -m experiments.fp_certification.repeat3d.near
python -B -m experiments.fp_certification.repeat3d.tail
python -B -m experiments.fp_certification.repeat3d.summary --write
```

重算应对照组顺序、正负判定、整数最小值和计数。不同时间、系统和编译环境的计时或含计时的文件摘要一般不同。各开发表的逻辑上限是 300 秒和 4 GiB，脚本检查是否超限并拒绝将超限结果发布为成功。主比较的原生接口只接受内部生成、形状和量级已核定的数组。不要将其当作接收任意证明字节的通用检查器。

## 4　尾部诊断的计算口径

低正裕量输入由 F0 事后筛选。$z$ 为注意力加权聚合结果，$y$ 为输出投影与残差相加后的值。先固定其中之一，再对尚未计算的后续算子建立目标类和竞争类之差的下界，最后以实际完整前向做对照。固定更多中间值会增加逐输入计算成本。

给定精确操作数大小上界 $t$，无溢出时用 $H(0)=0$，$t>0$ 时
$$
 H(t)=\max(2^{-150},2^{\lfloor\log_2 t\rfloor-24}).
$$
若输入中心与半径为 $c_i,r_i$，权重为 $w_i$，记 $T_i=\sum_{a\le i} c_aw_a,\ V_i=\sum_{a\le i}r_a|w_a|$。从 $R_0=0$ 逐项计算
$$
 B_i=R_{i-1}+H((|c_i|+r_i)|w_i|),\qquad
 R_i=B_i+\mathbf1_{i>1}H(|T_i|+V_i+B_i).
$$
前者上界包含本次乘法后的舍入误差，后者增加累加误差。第一次加零精确。逐项归纳得总读出误差至多 $V_d+R_d$，共同输入扰动对比两列时可使用列差绝对值。该诊断提供了可测试的收紧方向，尚未建立共享输入分组上的同等代价和保证。
