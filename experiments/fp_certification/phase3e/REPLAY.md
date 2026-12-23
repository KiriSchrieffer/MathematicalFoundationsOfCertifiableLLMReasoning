# Phase 3E 复核指南

[正式报告](README.md) · [冻结协议](../phase3d2/PHASE3E.md) · [v1 清单](../phase3d2/freeze.json)

## 1　只读检查

在仓库根目录使用 Python 3.12。环境、编译器与包版本见 [batch.json](results/batch.json)。完整训练输入复核还需要 PyTorch，真值和旧方法的重新计算要求支持 AVX2 的 CPU、g++、GMP 和 MPFR。本地试验未使用网络或 GPU。

```powershell
python -B -m experiments.fp_certification.phase3d2.lock
python -B -m experiments.fp_certification.phase3e.train --audit
python -B -m experiments.fp_certification.phase3e.integrity
python -B -m unittest discover -s experiments/fp_certification -p "test_*.py"
```

`--audit` 只从已保存张量和种子复原训练输入，验证日志、权重和摘要。它不会开始训练。`integrity` 检查每模型归档、预算、热态顺序、成员与消融统计、两组模型的唯一性和开发集重现，核对解压后的字节摘要。它不等于重新运行全部 183 个数值核。

## 2　重算单模型

```powershell
python -B -m experiments.fp_certification.phase3d2.fresh --seed 123 --development-check --out replay-official-123.json
python -B -m experiments.fp_certification.phase3d2.fresh --model experiments/fp_certification/phase3e/results/prospective/50001/model.npz --out replay-prospective-50001.json
```

使用未占用的输出路径。`fresh` 输出 `evidence.policies.{middle,signal}.levels`，每行依次是组数、检查成员数、累计 F4 数和累计 F4 加半 ULP 数。与对应模型 `seal.json` 的 `production.policies` 对照。正式批在原始压缩账本加入实际种子，开发入口用空的种子占位。因此核对归一化权重、掩码、根集合、逐层计数和决定内容，不能只比较不同封装的字节数。

正式首训不覆盖也不重复。要独立重跑全量验证，请复制本项目源码、冻结参考文件、官方权重与前瞻首训工件到另一工作目录。保留 `phase3e/results/training_summary.json` 及每个前瞻目录的 `attempt.json`、`training.json`、`model.npz`、`inputs.npz`、`train.csv`，保留 `results/audit-ready.json` 对审计源码的固定摘要。其余正式输出使用新的空位置。在对应副本的仓库根目录依次运行以下命令。

```powershell
python -B -m experiments.fp_certification.phase3e.schedule --limit 18
python -B -m experiments.fp_certification.phase3e.secondary --workers 8
python -B -m experiments.fp_certification.phase3e.integrity --output experiments/fp_certification/phase3e/results/integrity.json
python -B -m experiments.fp_certification.phase3e.report
python -B -m experiments.fp_certification.phase3e.controls_report
python -B -m experiments.fp_certification.phase3e.gain_witness
python -B -m experiments.fp_certification.phase3e.residual
python -B -m experiments.fp_certification.phase3e.figures
```

主调度器按固定顺序提交不同模型，每模型一个进程和一个数值工作线程，编译库在运行时建立。次要机制核验可以在主调度完成后单独运行，也可以像本次一样只消费已封存并完成主审计的模型。切勿以操作系统返回顺序代替冻结清单顺序。若主批已有完整记录，调度器跳过已完成或已隔离的模型；不会自动覆盖未结束的首次尝试。

## 3　验收路径

- [train.py](train.py) 在隔离的训练进程里调用原始 `train_one`。训练和测试输入用 uint8 无损保存，恢复为小端 int64 后检查原张量摘要。模型以七张矩阵的位串与归一化格点双重绑定。
- [schedule.py](schedule.py) 负责按序派发、外部资源监测及隔离。[worker.py](worker.py) 从权重生成根和策略账本，写盘、刷新、重新载入、解压及核对，清空指数缓存后反序重建。两棵判定树和每个输入方向的申报内容必须逐字节相同。证书生产和冷重算共用每模型 300 秒与 4 GiB 预算。主批报告中的时间含编译与证据读写，不含训练、热态重复、F0 和事后统计。
- 在共享表上，使用 PCG64 的种子序列 `[20261222, 模型种子]`，每轮随机排列两种策略，第一轮预热，后五轮计时。每次输出摘要都须匹配冷计算。单策略归费时间等于共同流程时间扣除另一策略独占的生产、编码和重算部分，共享构表、编译和根证据费用全部计入。两种策略的归费时间不能相加解释为实测总时间。
- [truth.py](truth.py) 在主树封存后构造独立的单线程 F0。原始 C++ 代码显式禁止乘加融合，逐项累加，指数以 MPFR 双端点复核。每模型两次全域扫描分别得到状态和裕量，严格非正集合须相符。两次扫描统计同一个 $64^4$ 输入域，不能相加作为样本数。另对 22 条完整 logits 做多路径核对。
- [assess.py](assess.py) 独立枚举残余组成员并确认所有非正 ID 属于残余集。逐层核对孩子与父组的集合关系、每个接受组和失败集的交集、首次获证组大小和双向差。对所有新触发项重算未投影 F4 的全部竞争类及两套标量前向。整棵树的 F4 通过记录由正的向下界保证旧精确界为正。父证据继承，后续 F4 追平的输入从净增中去掉。
- [secondary.py](secondary.py) 和 [mechanism.py](mechanism.py) 单独重建历史的 in、out、full、refine。核对掩码摘要，共用冻结的分数组、分支逻辑、四个界与 44 位尺度。F1 中未扣损失的实数分子下界严格为正即可判 R 通过。否则只提出候选反例，在原始实数指数上界中检查成员、符号及竞争类。跨零项回到 128 至 1,024 位区间 DP，不能判定则保留未决。`witnesses(partition)` 还原组序号、输入 ID、竞争类与精度。该批未参与主算法选组，不把其快速复核时间作为四种方法各自的成本。

## 4　文件索引

- [主统计](report/summary.json)、[每模型表](report/models.csv)、[逐层与预算明细](report/detail.csv)、[各队列曲线](report/curves.csv)、[首次获证组大小](report/first_sizes.csv)。
- [旧机制复核汇总](report/controls.json)、[逐模型逐分区对照](report/controls.csv)、[训练记录索引](results/training_summary.json)、[主审计记录](results/integrity.json)。
- [F3/F4 精确分离](results/gain_witness.json)和[全部 517 个正确漏证输入](report/missed_inputs.csv)由事后核对程序生成。证据中的剩余输入已经过两套独立整数程序逐项复算，未作为追加覆盖。
- 每个模型在 `results/official/<seed>` 或 `results/prospective/<seed>` 下。`root.json.gz` 保存共同残余域，`middle.json.gz` 与 `signal.json.gz` 分别保存完整判定、界和证据。`seal.json`、`sealed.json`、`warm.json`、`resource.json` 对应生成、预算、重复计时与外部监测。`truth.json`、`fail.npy`、`low.npy` 对应真值、全部非严格 ID 和低正裕量 ID。`assessment.json` 记录成员审计、所有消融和额外精算。`complete.json` 绑定归档。若有 `quarantine.json`，一律按失败处理。
- 结果口径依赖冻结权重、计算顺序及所列数值环境。程序实现和实验复核没有替代通用的机器形式化证明。
