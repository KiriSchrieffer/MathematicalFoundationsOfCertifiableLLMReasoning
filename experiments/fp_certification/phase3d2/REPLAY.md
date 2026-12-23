# Phase 3D.2 复跑与证据说明

[报告](README.md) · [数学证明](PROOFS.md) · [冻结协议](PHASE3E.md)

以下命令从项目根目录运行。开发环境为 Python 3.12.10、NumPy 1.26.4、psutil 7.2.2、g++ 13.2.0，详细版本见 [freeze.json](freeze.json)。新原生核需要 C++17 与带符号 128 位整数，使用已有 3D 的固定点内核。验证既有记录需要保留原始权重、3C 和 3D 相邻目录。三开发模型使用公开 4-64 索引中的原始 NPZ 并核对摘要。

## 检查本地快照和现有结果

```powershell
python -B -m experiments.fp_certification.phase3d2.lock
python -B -m experiments.fp_certification.phase3d2.summarize
python -B -m experiments.fp_certification.phase3d2.cost
python -B -m experiments.fp_certification.phase3d2.ablation
python -B -m unittest discover -s experiments/fp_certification -p "test_*.py"
```

第一条重算清单、实验工件和代码摘要、模型队列与随机种子派生值。环境差异另列，正式运行前须按协议核对。第二条重读两策略的账本，逐层与 F0 失败集求交集，并重新计算摘要。第三条重新构建旧分组树和预算曲线。第四条固定触发记录，单独更换半径。测试含实际 g++ 可用时的原始权重重建。

## 从权重独立重建

```powershell
python -B -m experiments.fp_certification.phase3d2.fresh --seed 123 --development-check --out repeat-123.json
python -B -m experiments.fp_certification.phase3d2.exact_audit --output repeat-exact.json
```

第一条从权重开始，不使用历史认证和 F0 判定进行选组。两次完整求证后才用 `--development-check` 对比原始档案。可换为 17194 或 1951。附加的 `--model` 输入支持已提供的同形状原始权重文件，替代 `--seed`，不与开发校验参数同时使用。该文件应只包含 E、P、Q、K、V、O、U 七张小端 binary32 矩阵。第二条复核已归档的所有新判据调用及净增路径。

若要只重算 3D 剩余部分和判据账本，执行下列命令，使用新目录以免覆盖。

```powershell
python -B -m experiments.fp_certification.phase3d2.experiment 123 --out repeat-ledger
```

核对解压后的原始 JSON 内容。时间、压缩文件的宿主元数据和峰值内存随环境而变。不可把单次用时当作速度置信区间。

## 数据解释

`results/pilot-{seed}.json` 保存主机、代码摘要、每层耗时和累计审计。`results/{policy}-{seed}.json.gz` 的 `records` 每行含原始根序号、深度、四个位置的 token 集、F4 通过位、组合通过位、成员数、旧加权最小值、筛选信号最小值。最后两项使用 $2^{-44}$ 刻度，需至少 16 刻度才能通过 F4。

`proofs` 提供被复核行的从零开始的序号和竞争类证据。`uniform`、`coupled`、`ranged` 分别对应证明稿式 (7) 的三界；`weighted` 是三者最大值，`lower` 是换算后的未加权下界，后五项都按 $2^{-40}$ 向下记录。验收使用正的加权下界。一个正加权下界向下转换后可能显示为零。`records` 内的通过位是该节点的直接判定，统计时另计继承。

`results/fresh-{seed}.json` 包含两次完整计算的时间与确定性证据摘要。摘要必须与用外部受信权重重算的结果相同。它不是能单独证明模型正确的凭据。原生核不接受任意外部证书字节。若出现范围冲突、分区不完整、哈希不符或未判定的舍入，请保存该失败批次并停止发布。
