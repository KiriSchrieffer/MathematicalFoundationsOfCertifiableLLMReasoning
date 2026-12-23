# Phase 3E.2 数值研究与独立审查

[上层任务](../GOALS.md) · [进度](PROGRESS.md) · [完整核验回执](results/numerics_audit.json) · [文献边界](LITERATURE.md) · [封存接口](PROSPECTIVE.md)

这里仅记录问题 3、5、6 的专项研究，以及对其他工作线的独立审稿。所有 151 个官方和 32 个旧训练模型均属于回顾性数据。目录中未训练任何新模型。未见样本由上层统一执行，结果与这里的旧数据分开。不进入 Phase 3F。

## 主要结论与定性

分级遵循上层 A 严格解决、B 可重复实证突破、C 指定条件下不可达、D 已证限制或反例、E 未解决。表内只给各个子命题分级，不把局部证明升格为整个问题已经完成。

| 问题 | 已有证据 | 不能推出的结论 |
|---|---|---|
| 3 联合优化 | **A** 给定旧误差表，选项、舍入因子和真实分母的差值、严格条件与判定门槛。**D** 同一组极值摘要不能总判定转正，实际函数及全部奇异值也不足以确定容量 | **E** 尚无适用于所有训练分布的非平凡净增保证。原 32 个旧训练模型没有复现 F4 对 F3 转正 |
| 5 共享分母 | **A** 固定 $h$ 的概率向量数量上限、全部逆像和固定系数的改善上限。**C** 旧 signal 残余树仅替换实际分母不增加覆盖。**D** 两头常数乘子有严格差距，交叉乘子仍可能不完备 | **E** 没有对任意多头网络、变化的 $h$ 与一般预算给出统一高效完备算法 |
| 6 局部误差 | **A** 前缀格点、定向误差、分母乘子与可变峰值的两侧末端可靠性。**B，仅旧固定名单** 相比 H 新增 32，其中 8 个由多例证据交付。**D** 乘子精确优化可提高下界却没有新增通过 | **E** 这 8 个多例输入来自同一模型。不能据此断言未见模型上的频率与加速，半 ULP 公式单独也没有解释全部收紧 |

### 先读哪一份

- [增益的三步分解](GAPS.md) 解释旧 1,213 个真实 F4 转正输入为何只用绑定 token 即可。三组确切网络构造区分绑定 token、绑定舍入因子与使用实际分母。所有合成构造都已能被旧 H 认证。
- [极值间隔预判](GAIN_GATE.md) 在保留 F3 两极的同时追踪次小差距。在 4,646,558 次旧分区调用中只剩 38 次需要额外 DP，所有符号均提前决定。F3 本身已有成本，单独求 F4 仍更便宜。
- [参数表达反例](ROTATION.md) 给出同实际 logits、同注意力和同谱而离线认证容量不同的显式二进制浮点模型，区分分区预算与数值语言。
- [分母的真实执行敏感度](DENOMINATOR_STATES.md) 证明固定 $h$ 后只需 $O(K^2)$ 个舍入断点便能完整描述所有备选分母。旧输入中一个保序括号变化导致并列。放宽域上的严格负号不可误读为原图错误。
- [多头理论与反例](MULTIHEAD.md) 给出常数及交叉乘子、混合见证和两头合成网络上的明确松弛差距。验证器确认的是有理系数表上的最优值，原网络到该表的正确性需单独证明。
- [精确累加路径](PATH.md) 刻画固定有向无环图中，最终和、前缀、保序括号与任意重排的最大所需有效位数，附独立势函数核验。不能套用到依赖未来分母的未固定边权。
- [数值方法和证据协议](METHODS.md) 与 [同组消融](RESULTS.md) 分开说明证明、调用条件、已有证据的继承、真实多例贡献与成本。局部 N 的生成在开发模型上比旧 H 慢。它的作用是收紧困难方向。
- [有序区间末端](TERMINAL.md) 支持最高得分变化的积，返回严格胜出、指定方向落败、共同并列或未决。宽区间的负结果与实际触发域须分开解释。
- [原生快速表的 MPFR 审计](NATIVE_REVIEW.md) 与 [实秩整数界审稿](RANK_REVIEW.md) 均独立于上层生成器。数值覆盖、结构容量及墙钟是不同口径。

## 直接使用

生成与核验均接收从外部可信来源恢复的 3C 权重。下列三行只验证列出的竞争方向，若想证明全部方向，可令 `rivals=None`，或另行核实其他竞争类已有的正证。

```python
from experiments.fp_certification.phase3e2.numerics import numeric, verify
proof = numeric.Numeric(w).prove(axes, rivals)
ok = verify.Checker(w).accepts(axes, rivals, proof)
```

`verify` 接受合法的正、负下界记录，`accepts` 还要求全部指定加权下界严格为正。语义漂移、非法输入、数值越界与计算未决均不得计为通过。旧触发消融使用 `controls.Controls(w).evaluate(axes,rivals)`，生成研究对照，不作为生产接受入口。不同峰值的末端另用 `terminal.decide(w,front,axes,rivals)`。未见模型的 F3/F4 先验封存见 [PROSPECTIVE.md](PROSPECTIVE.md)。

## 复算与归档

在项目根用 `python -B`，避免写入冻结目录的缓存。快速核验命令如下。

```powershell
python -B -m experiments.fp_certification.phase3e2.numerics.prospective
python -B -m experiments.fp_certification.phase3e2.numerics.check_bundle
python -B -m experiments.fp_certification.phase3e2.numerics.denominator_witness
python -B -m experiments.fp_certification.phase3e2.numerics.test_rotation
python -B -m experiments.fp_certification.phase3e2.numerics.test_multihead_conflict
python -B -m experiments.fp_certification.phase3e2.numerics.ownership
```

`check_bundle` 重跑 54 项测试，重算实秩小域候选和全部分母逆像，复核历史名单、结构对照与回执摘要。它不重跑所有昂贵训练、全域速度测量和旧历史消融。当前 [数值审计回执](results/numerics_audit.json) 的 SHA-256 为 `9d5d5897e11f9d5c5132aa98301776aece853620a6f0713d5364bff139af48a0`。首次实秩审查与追加文献后的文档摘要单独记录。若上层文档或实现再修改，先核对具体变化并保留原件。

完整重算以下模块时，以 `python -B -m experiments.fp_certification.phase3e2.numerics.` 加模块名和参数运行。带输出参数的命令须指定尚不存在的文件，建议放在新建的临时复核目录，不覆盖原始回执。耗时字段会自然变化，数学决策、模型摘要和输入计数应相同。

| 模块及参数 | 复算内容 |
|---|---|
| `precision_audit --output NEW.json` | 904,718 个历史残余积的分母有效位 |
| `gaps --output NEW.json.gz` | 3,447,968 节点的固定误差表分解和实际分母上限 |
| `legacy_split` | 原两个转正案例的严格逐路径分解 |
| `trigger_audit --output NEW.json.gz` | 固定 655 次 H 触发、切点、核验和逐输入事后复查 |
| `isolation_audit --output NEW.json.gz` | 同系数乘子与符号、半径、列选择等消融 |
| `performance --out NEW.json.gz` | 三个开发模型局部成本的配对重跑 |
| `gate_study --scope legacy --workers 2 --output NEW.json.gz` | 旧四分区先预判，再对照全部原 F3/F4 矩阵 |
| `gate_study --scope residual --workers 1 --output NEW.json.gz` | 固定旧 signal 节点上的预判 |
| `denominator_audit --workers 2 --output NEW.json.gz` | 已知 517 项的分母反事实，须与生产求证隔离 |
| `native_audit --out NEW.json`、`native_faults` | 快速固定小数、MPFR 有向指数和慢路径异常 |
| `terminal_audit`、`terminal_near`、`terminal_native` | 小域、宽窄端点与 AVX2 原生核对 |

原生复核需要兼容的 g++、GMP、MPFR 及相应 CPU 指令。旧模型访问依赖原项目完整快照。未将历史计时和本文的数值程序成本合并。
