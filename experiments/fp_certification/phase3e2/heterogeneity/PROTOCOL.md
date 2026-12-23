# P7　异质性前瞻评估计划 v1

这是一个独立的模型级预测评估。它不影响权重选择、覆盖认证、切分、停止条件或费用比较。183 份历史模型均参与探索，包含原开发三例和此前新训的 32 份。历史参数、阈值和所选预测器均是在观察旧结果后确定，不能用于盲测结论。

## 1　样本和隔离

与 Phase 3E.2 统一前瞻批次一致。须在训练前由主实验给出固定数量、种子顺序、训练代码和结果缺失处理。建议 96 个同分布新模型，不以中间效果增删。单个模型为独立统计单位。若最终配对数少于 32，所有比较只作描述。训练缺失或判据异常按主实验记录，不筛除困难模型，不重训替补。统一实验若因异常停止则本分册不自行宣布成功。模型有关系或运行有共同随机性时，独立性推论相应受限。

权重生成后、任何新结果可见前，调用 `model.predict(w)`，保存完整输出和其摘要。输入 `w` 是图 F 的七张 Python 整数矩阵，单位 $2^{-149}$，形状为 4-64-32。返回 `version, weights, parameters, estimates, support`。`weights` 与 `pipeline.signature(w)` 同义。`parameters` 是规范化 `params.json` 的 SHA-256。接口仅用权重、固定的特征公式和冻结参数，不接收模型编号、任意真值或认证反馈。`estimates` 是未经取整的预测项数，不声称为无偏期望或严格上下界。

权重数值的 binary64 方向模型与真实 FP32 执行图有别。它按固定的末尾 token、目标、首个达到前缀最大值的位置和前缀最大值分组，分竞争类统计加性阈值命中数。两个自由轴按排序累计，既不产生所有输入标签，也不调用 F0 计算。阈值统计可能接近真实任务结果，本身属于依赖网络前端的计算型估计。它与纯权重尺度、参考认证后的起点残量和事后标签应分开报告。不得据此择优生成证书。

## 2　四个量与模型

以 $D=64^4$ 和固定四层切分规则计输入个数，每个模型权重相同。

| 名称 | 观测量 | 冻结结构预测自变量 |
|---|---|---|
| split | signal-H 减 middle-H | 每个分组选择阻碍质量最大的一类，平局再取低正裕量质量最大者，再平取编号小者。按此类估计中点与信号树阻塞正质量之差并求和 |
| H | signal-H 减 signal-F4 | 方向计数的逐行最大值，分别按近似 F4 和 $3\times10^{-5}$ 的半径求累计，前者减后者后截于零。另加最后严格最大子域的近似 F4 正裕量带计数 |
| frontier | 新方法实际证数减 signal-H | 主竞争类信号切分后阻塞正质量加不超过 $3\times10^{-5}$ 的行最大值正裕量带计数 |
| headroom | 严格正确数减 signal-H | 与上一行相同，另用实际剩余量拟合。只描述，不进行第二次检验 |

前三个为主要目标。`frontier` 的训练标签来自 183 个 `historical_v2` 的新方法独立验收结果。它恰与 `headroom` 在旧数据上一致，仍在新样本中分别统计。采用 $g(z)=\mathrm{sgn}(z)\log(1+|z|)$ 变换响应量和各特征。特征按训练集均值与总体标准差标准化，标准差小于 $10^{-10}$ 则使用 1。所有拟合为带截距的岭回归，最小化训练集平方残差**和**加斜率平方和，截距不惩罚。反变换后的预测截到 $[0,D]$，若实际净差出现负数则按实际带符号值计损失。绝不按结果微调或重拟合。

## 3　比较口径和失败条件

每个目标与五个同样拟合的基线比较。`constant` 只有截距，`prior` 输入 $D-\mathrm{prior}$ 作为旧共同起点未证个数。`accuracy` 使用 F0 错误个数，`margin` 使用 F0 正裕量不超过 0.01 的个数，`joint` 联合准确率、裕量与起点三个变量。后三种是事后对照。另报固定预测 0 的 `zero`，专门检查大量目标为零时的表现。

主要损失为每模型 $[g(\widehat y)-g(y)]^2$。对每个目标和拟合基线取配对损失差，即基线损失减结构预测损失。严格正计胜，严格负计败，精确相同计平。平局从条件符号检验分母删除。零假设为独立同分布模型上、给定非平局时胜率不超过 $1/2$，备择为严格更高。若胜、败数为 $w,l$，单侧精确概率为 $2^{-w-l}\sum_{i=w}^{w+l}\binom{w+l}{i}$，全平给 1。此检验不检验总体均方损失差的符号。

每个主要目标的主张要求胜过全部五个拟合基线，交并检验取五个概率中的最大值。对三个目标按 Holm 逐步法控制族错误率 0.05。一个目标仅在校正后通过，且样本平均损失同时严格小于五个拟合对照及 `zero` 时标记 `clears_rule`。非零模型不足五个时标记 `rare_nonzero`，即使总体比较通过也不声称能可靠识别罕见事件。报告各基线的实际胜平负、原始与校正概率、平均损失和差值，不把非显著结论表述为等价。

附报模型级配对百分位区间、原始计数绝对误差、总数和 Spearman 等级相关。有并列取中秩，常量预测或结果时相关不可定义。使用 NumPy PCG64，种子 2026122207，按输入记录顺序抽取同一组 10,000 套模型索引，取 2.5% 和 97.5% 分位数。区间仅作描述，对重尾、极少非零项和多个比较均应谨慎。算法不得从前瞻数据修改。

## 4　接口与核对

```python
from experiments.fp_certification.phase3e2.heterogeneity import model

# At weight creation, before measuring any proof or F0 outcome.
prediction = model.predict(w)
# Persist the entire prediction in the parent experiment's sealed archive.

# Only after measurements are final, enter the observed integer counts.
record = dict(prediction=prediction, weight_sha256=outcome_weight_sha256,
              strict=strict, signal_H=signal_H, middle_H=middle_H,
              signal_F4=signal_F4, frontier=frontier, prior=prior, low=low)
report = model.evaluate(records)  # list of all matching records in frozen order
```

`weight_sha256` 如提供，应从结果权重回执独立获取。`evaluate` 检查预测参数标识、支持量与预测一致、重复权重、给定的权重摘要与计数嵌套。它不验证封存发生在测量前，仍需核对主实验的时间顺序、预测文件摘要和权重摘要。`targets` 下分别给出四个量的 `metrics` 与 `paired`，前三个目标另有 `intersection_p, holm_p, clears_rule` 字段。
