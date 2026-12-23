# 3F 的复算与审计说明

这份材料用于选题。所有复算只读旧目录，不训练模型，不抽取确认性样本。快速了解结论可先读 [主方案](README.md) 和 [四项核对](ATTRIBUTION.md)。操作命令均从项目根执行。

## 快速核对

```powershell
python -B -m experiments.fp_certification.phase3f.integrity
```

只需 Python 标准库及本项目的相邻目录。该命令检查本地相对链接、Python 源码、上一阶段清单摘要、逐模型整数关系、3,757 份排列及取舍字、有限总体阈值和 3F 文件清单。核对的是已保存的证据和数字。它不会重新训练、重新生成投影或从头重建全部真值。`--review` 只检查数据一致性。`--seal` 只能首次创建本目录的事后清单，已有文件会拒绝。清单本身不列在自身对象中，忽略字节码和缓存目录。清单只能帮助发现偏差，不能证明时间先后或替代实验预注册。

## 完整复算

实测环境为 Windows x64、Python 3.12.10、NumPy 1.26.4、psutil 7.2.2、MinGW-w64 g++ 13.2.0，使用 128 位整数扩展和 GMP。需要完整的 3E.2 目录和原先的上游依赖。本页最后的离线图形检查另需 Python Playwright 和本机 Chrome 或 Chromium。实测使用 Windows 单进程核心绑定和若干并行批次。此处没有跨平台可复现性声明。

先核对上一阶段。第三条检查 3D.2、3E、3E.2 的源与锁。旧结果不允许写回。

```powershell
python -B -m experiments.fp_certification.phase3e2.analysis.release
python -B experiments/fp_certification/phase3e2/analysis/headlines.py
python -B -m experiments.fp_certification.phase3e2.analysis.validate sources
```

再核对本次的组合、浮点模板和已见模型。各模块默认逐字节对照已有输出。任何异常都应停下检查。全套运行需要数分钟以上，按当前设备可把两个 `--workers` 调低。C++ 动态库在临时目录编译。`-B` 禁止生成 Python 字节码。

```powershell
$pilot = 'experiments.fp_certification.phase3f.pilot'
foreach ($module in 'template_bounds','semantics','checks','stability','distribution') {
    python -B -m "$pilot.$module"
    if ($LASTEXITCODE -ne 0) { throw "$module failed" }
}
python -B -m "$pilot.planning" --workers 6
if ($LASTEXITCODE -ne 0) { throw 'planning failed' }
python -B -m "$pilot.profiles" --workers 6
if ($LASTEXITCODE -ne 0) { throw 'profiles failed' }
foreach ($module in 'all_budgets','ablation','supports','refinement') {
    python -B -m "$pilot.$module"
    if ($LASTEXITCODE -ne 0) { throw "$module failed" }
}
foreach ($module in 'audit','attainable','optimal','crosscheck','minimum','single','design','power') {
    python -B -m "$pilot.$module"
    if ($LASTEXITCODE -ne 0) { throw "$module failed" }
}
python -B -m experiments.fp_certification.phase3f.integrity
```

建议额外在干净进程运行以下两条。第一条在 Python 层限制可以打开的结果文件，重做短域 128 份的主区间、剩余根、权重求和及补点。第二条在禁用页面网络请求的浏览器中检查所有图档与布局。预览 PNG 是展示用快照，测试核对实际交互 HTML。

```powershell
python -B -m experiments.fp_certification.phase3f.pilot.boundary
python -B -m experiments.fp_certification.phase3f.pilot.diagram
```

需要从零生成数字时，仅在不含 3F 输出的工作副本中给生成模块加 `--save`。若改变现有输出，程序会停止，不可用该参数覆盖归档。`boundary`、`diagram`、`integrity` 不使用该参数。逐条数字核对应固定同一 Python、压缩库和数据布局，压缩流头不同也会触发文件差异。

## 证据路径和可信边界

| 文件 | 核查对象 |
|---|---|
| [根表与正反向](pilot/planning.py) · [不同反向递推](pilot/reverse.cpp) | 旧证据与正通过位、反向整根和单符号及跨对掩码。只读旧权重、原候选证据及协议。 |
| [中间根](pilot/profiles.py) · [预算曲线](pilot/all_budgets.py) | 满档取等与未决根、每个切口预算、同一预算和任意预算向量的界。`results/profiles` 为按种子命名的压缩 JSON。 |
| [双符号消融](pilot/ablation.py) | 使用相同逐模型下界，计算纯反例与加入双符号反例后的上限。 |
| [剩余根扫描](pilot/supports.py) · [补证](pilot/refinement.py) | 只读原始权重和位置证据，核对 6,103,480 个输入的两侧充分条件。`results/refinement/proofs.gz` 包含 256 根的补证历史、每档排序、接受字和最优值。 |
| [路径监测](pilot/boundary.py) | 限制 Python 访问的结果路径，拒绝之前的完整非正 ID、事后最优值和审计结论。旧实验源清单中的结果哈希从上阶段固定摘要的清单复查。不能据此声称操作系统隔离、第三方审计或形式化正确性。 |
| [完整参考](pilot/audit.py) · [逐点可达](pilot/attainable.py) | 解锁短域非正 ID，验证一、二符号排除、真实归因区间和诱导支持。仅在诊断阶段使用。 |
| [剩余根真值](pilot/terminal.py) · [精确最优](pilot/optimal.py) · [复核](pilot/crosscheck.py) | 按真值、S1 正侧和未排除集合分别解，复核给定全序及其整秩安全，独立枚举支持核对四项分解。 |
| [最少点记录](pilot/minimum.py) | 先从无真值的补证历史试删，再按完整参考做逐类型必要性检查。188 指固定额外信息接口中的最短证据，不等于全部程序只算 188 个点。 |
| [单边检验](pilot/single.py) | 由全部短域剩余根筛出只有一个未决支持且无严格负证据的根。对照实际最优曲线，查看哪些根有真实增益。 |
| [早期估算](results/design.json) · [样本量表](results/power.json) · [当前草案](experiment-design.json) | 192 份是较早功效情景。v0.1 建议采用 320 份。尚未冻结或抽样。 |

`.gz` 文件中，`results/bracket/short` 为按小端 64 位字存储的二值掩码，不能按 JSON 读。其余 `profiles`、`supports`、`optimal` 和 `refinement` 下的压缩文件均是 gzip 封装的 JSON。行级复核优先从 [全预算表](results/all_budgets/models.csv)、[短域精确归因](results/optimal/models.csv) 及 [逐点可达性](results/attainable/models.csv) 开始。所有大整数按十进制读为整型，电子表格自动浮点转换可能让低位丢失。

## 本地只读回放记录

`pilot.boundary` 第一次尝试时，源文件散列校验试图打开旧代码锁中的历史测试摘要 `results/choice_small.json`，被路径检查拦截。该步骤只需验证摘要，随后改为从已验证的上阶段清单核对历史结果的散列。正式的只读复算重新从每个模型的原始权重和既有排列开始。128 份模型全部通过。两个补证结果文件仅在计算出候选结果后读入比对，任一不同即失败。受监测的结果路径共 8,964 条，去重并排序，每个路径相对 `experiments/fp_certification`，以换行连接的 SHA-256 为 `eb934df45adb80feb053e780e5f6114c8b1a708f2439020b30dcc9cdb123b0d7`。这个摘要只标识文件路径，文件内容另由前后两轮清单校验。

## 防误解

材料中“另外一种计算”指改变递推、目标方向或枚举边界，并不意味着由不同团队编写。大根仍共用交换类假设，正反表共用部分前端。补证算法是在观察旧数据后设计的。复算过程不读参考，只能证明运行时的输入需求，不能恢复盲态。正式研究仍需独立审阅及拟议的 [3F.1–3F.4](ROADMAP.md)。
