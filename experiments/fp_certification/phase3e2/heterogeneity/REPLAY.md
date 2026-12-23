# P7　重放、先例与局限

## 1　入口和锁定内容

2026-12-22 07:23 UTC 已在新模型训练前固定[预测实现](model.py)、[特征](features.py)、[评分](statistics.py)、[参数](params.json)及[前瞻统计协议](PROTOCOL.md)。[锁文件](freeze.json)的 SHA-256 为 `73160cd7a69c849fe7758e3e808bce40ba01ea2cba9421cd572ee4a09ddf6a72`，规范参数的 SHA-256 为 `5a4850bca0b7f2dd75670fb28f36b847fe31797635c451af4ef42d8ea9e75ebf`。这是本地内容绑定，不是外部注册。

生成时只取七张权重。`model.predict(w)` 不读旧结果、样本文件、运行记录、训练编号、账号、时钟或真值。其返回的权重摘要仅用于核对封存记录。特征函数只使用数学、二分查找和 NumPy。冻结参数含 183 份训练量的拟合系数，没有逐模型 ID 或查询表。`model.evaluate` 延迟加载事后评分代码。后者虽能读入已提供的观测量，但不会调用或修改认证器。控制项按可见时间分为仅权重、完成共同起点后、取得 F0 结果后三层。任何使用后两者的结果均不得宣称只看权重。旧 151+32 模型只用于探索。新的预测必须由统一实验在真实结果产生前逐模型封存。

## 2　历史复查

从项目根目录执行，下列代码不会训练模型。对有确定内容的既有文件，脚本逐字节比较或逐项验证。历史计时不按字节重现。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -m experiments.fp_certification.phase3e2.heterogeneity.archive
python -B -m experiments.fp_certification.phase3e2.heterogeneity.extract
python -B -m experiments.fp_certification.phase3e2.heterogeneity.freeze
python -B -m experiments.fp_certification.phase3e2.heterogeneity.replay
python -B -m experiments.fp_certification.phase3e2.heterogeneity.localize
python -B -m experiments.fp_certification.phase3e2.heterogeneity.margins
python -B -m experiments.fp_certification.phase3e2.heterogeneity.replicas
python -B -m experiments.fp_certification.phase3e2.heterogeneity.analysis
python -B -m experiments.fp_certification.phase3e2.heterogeneity.stress
python -B -m unittest experiments.fp_certification.phase3e2.heterogeneity.test_heterogeneity
```

| 模块 | 复查对象 |
|---|---|
| [archive](archive.py) | 按发布清单核对原分组路径、每个终端覆盖、根质量和 H 继承。三个覆盖差与 [3E 逐模型表](../../phase3e/report/models.csv)精确一致。 |
| [extract](extract.py)、[freeze](freeze.py) | 从原权重计算[特征](results/features.csv)。按每个 `historical_v2` 的资源回执、审计摘要、重建权重和验收量拟合。`freeze` 只复算检查现有参数，不能自动覆盖。 |
| [replay](replay.py) | 183 份模型逐一重算 API 输入输出，摘要比对统一实验的 `pipeline.signature`。用独立标量、组合递推概率和 Bonferroni 闭检验核对评分。[历史 API 回执](results/historical_api_check.csv)为拟合内重放，不作泛化评估。 |
| [localize](localize.py) | 独立恢复每个差集成员所在的几何条件、实际竞争路径是否混组及秩阈值。 |
| [margins](margins.py) | 按旧低正例 ID 重算 10,054 条图 F 的逐位整数裕量，与原判据通过位联结。只在分析时访问真值。 |
| [replicas](replicas.py) | 按原 [R3 清单](../../../gross_reproduction/SHA256.json)核对同名的 151 份不同权重字节，仅提取结构量。排除两份无官方配对的控制，未按表现筛选。 |
| [analysis](analysis.py)、[stress](stress.py) | 汇总所有历史折、加强事后基线、三元组枚举、机会恒等式和假设功效。[功效表](results/power.json)按单个符号检验无平局计算，不能代表全部比较同时通过的概率。 |
| [测试](test_heterogeneity.py) | 小域逐输入分区、阈值、双向锐例、重复模型与错误位串、负净差保留、精确符号检验和 Holm 对偶。 |

原始训练标签取实际新方法认证总数减去旧 signal-H。预测时不假定新方法可恢复全部剩余项。历史校验表中两个输出相等，是 183 份真实回执恰好给出的结果。由此得到的两个预测方程当前完全相同，不能算作两个独立成功。

## 3　原始先例与评价范围

- [Gross 等的原始工作](https://arxiv.org/abs/2406.11779)提供最大值任务、注意力与读出结构分析的背景。本文只研究约定计算图、分区和证明义务下的输入数差，结论不能直接推广为一般模型泛化定理。
- [Unterthiner 等](https://arxiv.org/abs/2002.11448)已用训练后的权重统计预测网络准确率。因此“从权重预测模型表现”、简单尺度特征和模型间排序都不是单独的原创贡献。这里预测同一模型上不同证明规则的增量。
- [Jaeckle、Lu、Kumar](https://arxiv.org/abs/2107.12855)已研究用学习模型选择神经网络验证分支与改善下界。[Kaulen、König、Hoos](https://openreview.net/pdf?id=sfHgFfKDGJ)研究利用运行信息动态预判验证超时。本模块不控制分支或停止，只输出固定策略间的模型级差值估计。任何节省运行时间的主张还需完整另测。
- [Cawley 与 Talbot](https://jmlr.org/papers/v11/cawley10a.html)讨论模型选择导致的性能评估偏差。这里的架构和阈值都在看过旧结果后确定，所以旧留一、嵌套验证和跨队列比较只为探索。多重检验采用 [Holm 原始逐步方法](https://www.jstor.org/stable/4615733)。精确符号检验针对配对胜率，不代表平均损失的检验。

主要候选贡献是特定分区的差异定位定理、把混合结构和方向数值余量分开建模、并让净收益预测可在独立权重到达时被反驳。排序计数、线性回归、符号检验、选择偏差本身均不是首创性依据。没有确认同口径直接先例，不能由此声明优先权。

## 4　失败记录和未识别项

- 历史三例拟合后外推不稳。只看权重尺度无法在三项目标上稳定改善截距基线。未处理方向重叠的计数会显著高估数值困难。简单方向估计对 1951 尤为敏感。
- 第三项目标的 133/183 个旧模型剩余为零。留一预测总计明显偏低，且模型间差异与训练实现不能由同名种子推断为相同。缺乏干预实验，不能把模型难度归因于某个特定参数、某一步训练或某个初始化。
- 第一次静态导入检查误把标准库 `bisect_right` 也排除了。修正测试以明确允许这一个用于排序计数的标准库函数。冻结特征代码、统计流程和参数均未改变。
- 新模型复核由上级实验统一开展。未读取新模型结果进行阈值调整，未使用预测反馈选择证书。若实际样本与计划不符，应按前瞻协议记录并单列。
