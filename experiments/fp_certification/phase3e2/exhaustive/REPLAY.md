# 穷举基准的复核方法和范围

[入口](README.md) · [舍入与计算图](GRAPH.md) · [五位置后验接口](binding.py)

## 数据边界

- [主运行清单](results/v1/plan.json) 固定 3E 发布清单、3D.2 队列和 [scale-v1 清单](../results/scale_v1/design.json)。四位置模型取原官方 151 份和原历史训练 32 份。五位置取原顺序的 10 份已封存权重。训练组保留旧目录名 `prospective`，在本研究中属于回顾数据。没有创建新权重或新种子。
- 对每个模型，先从权重执行完整 F0，写入 `failed.npy.gz` 并读回。四位置旧失败 ID、本次尺度证书的分组状态和已有抽样只在本次 ID 封存后用于交叉核对。五位置另有直接 MPFR 的独立重放，它先保存全域 ID、并列列表和计数，再读取主扫描结果。
- 首个版本的 K=5 聚合问题和门槛在此前已确定。现在能看到全部严格集合，后续任何依赖本批信息的新方法只能给出回顾性表现。此处接口供封存后核验，不能用于未封存搜索或挑选有利样本。

## 复用接口

在仓库根目录，`w` 是 3C 所用的原始整数格点字典。已编译库可以在同一进程连续用于多份模型。下例省略权重加载。

```python
from experiments.fp_certification.phase3e2.exhaustive.engine import build, scan

with build() as lib:
    compilation = lib.build_info
    report = scan(lib, w, strict_only=True)
    failed = report["failed"]
```

`strict_only=True` 为默认设置。`failed` 是按 C 顺序升序排列且不重复的 `uint32` 一维数组。`strict` 为严格正确数，`target_ties` 为目标与最高对手相等数，`strict_wrong` 为目标严格落败数。`low` 默认为空值，传 `strict_only=False` 才另计算 $0<\widehat y_m-\max_{j\ne m}\widehat y_j\le 1/100$ 的 ID。`elapsed_s` 包含验证、转换、制表、扫描和 ID 展开，不含磁盘 I/O 与编译。`timing.prepare` 包括 `validate_pack`、`front`、`exponent` 和位图分配，不能将这些子项再加一次。`timing.scan` 是遍历本身，`timing.compact` 是按位收集结果。程序使用一个紧凑位图，另开向量保存 ID；若需展开超过 4 亿项会拒绝该操作，防止意外的巨型分配。此限制在本批 193 份中没有触发。

需核对一份已经完全封存的五位置证书时，可以读取不可写的历史参考集合。

```python
from experiments.fp_certification.phase3e2.exhaustive.binding import verified_ids

failed = verified_ids(w, seed)
```

此处 `seed` 必须与权重字典及 `5-64` 的原封存清单相同。默认核对两个完整扫描以及绑定的权重摘要、形状、命名计算图、C 序、数量和内容摘要。显式传 `repeat=False` 只校验主档案。它不会运行训练、选组或修改任何已有证据。主归档在 [complete.json](results/v1/complete.json)，首次装载在代码中固定该文件的 SHA-256。各模型分组细节在 `checked.json` 与 `histogram.npy.gz`。第二份五位置记录在 [reference_v1](results/reference_v1/)。

## 复跑与故障检查

Python 3.12.10、NumPy 1.26.4、psutil，x86-64 处理器带 AVX2 与 POPCNT。主程序使用 g++ 13.2.0、GMP 和 MPFR 4.2.1，复核反汇编需要 objdump。旧程序和权重只读。下列命令可直接核对现有回执或执行独立小检查。

```powershell
python -B -m experiments.fp_certification.phase3e2.exhaustive.summary
python -B -m experiments.fp_certification.phase3e2.exhaustive.agreement
python -B -m unittest experiments.fp_certification.phase3e2.exhaustive.test_engine -v
python -B -m experiments.fp_certification.phase3e2.exhaustive.calibration
```

完整扫描驱动按首轮固定路径做排他创建，已存在时拒绝覆盖。使用 [replay.py](replay.py) 在父进程和各子进程中显式设置新的输出子目录，必须以 `replay_` 开头且尚未存在。复跑时间戳、机器状态与编译产物摘要可能变化，逐模型比 `failed_archive.raw`、严格数量与分组计数。第二条完整扫描可以单独写新目录，最终对照的是固定主发布，不需要修改原档案。只需要小规模试运行时可选最后一行，它只处理已封存的四位置模型 50。

```powershell
python -B -m experiments.fp_certification.phase3e2.exhaustive.replay primary replay_v1
python -B -m experiments.fp_certification.phase3e2.exhaustive.replay reference replay_reference
python -B -m experiments.fp_certification.phase3e2.exhaustive.replay smoke replay_example --workers 1
```

## 账面成本和可比较性

主扫描每个工作进程只使用一个线程。最多五个模型同时执行，加上队列管理进程共六个 Python 进程。临时编译发生在进程池启动前。每份 `checked.json` 的 `peak_bytes` 是其工作进程截至当时的历史峰值，该工作进程可能先前处理过更大模型。不能把它当作每个模型的精确增量内存。工作进程为较低调度优先级，吞吐会受系统负载与异构核心调度影响。墙钟比值在不同机器或不同时段没有严格的因果含义。

主扫描中，模型校验、端到端表生成和状态收集计时；加载、压缩、回读、独立整数探针、旧档案比对及第二份全域参照另计。旧 Phase 3E F0 同时计算了额外裕量，且用不同路径两次遍历。旧时间和这里的主时间不可作为单一优化因素的消融。尺度证书只覆盖严格集合的部分，若无同集合复核或明确的补证成本，速度比不构成同覆盖优势。

## 封存检查

[主结果](results/v1/complete.json) 与[独立结果](results/reference_v1/complete.json) 的 SHA-256 均固定在 [binding.py](binding.py) 中。模型绑定使用来自原始权重的精确整数格点字典，遵循旧程序对两种有符号零的统一处理。逐文件存有原始模型摘要和归档数组内容摘要。[小规模复跑](results/replay_validation/agreement.json) 已以独立输出目录实际执行，检查了 Windows 子进程输出重定向、旧档案逐项比对及摘要一致性。
