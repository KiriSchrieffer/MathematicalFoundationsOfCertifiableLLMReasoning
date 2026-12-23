# Gross 等 Max-of-K 复现基准 · Phase 2A

先读[中文研究报告](reports/REPORT.md)、[最终审计](reports/AUDIT.md)及[进度](PROGRESS.md)。数学问题和证书推导见[精读笔记](reports/MATH.md)，原始来源、版本和配置见[版本核对](reports/VERSIONS.md)和[源码映射](reports/UPSTREAM.md)。本平台面向固定权重、有限均匀输入域、单层单头带绝对位置编码的最大值模型。结论按模型、域和数值口径限定。

## 先核验已保存的工件

从项目根目录进入本目录。用 PowerShell，保持 Python 断言启用。无需访问网络、GPU、远程仓库或账户。见[环境](environment/README.md)、[事前协议](PROTOCOL.md)、[冻结配置](configs/plan.json)。

    Set-Location experiments/gross_reproduction
    $py = '.venv/Scripts/python.exe'
    & $py -m unittest discover -s tests -v
    & $py -m scripts.cache --check
    & $py -m scripts.summary --check
    & $py -m verification.replay
    & $py -m scripts.audit --check

verification.replay 从权重重做所有组的不等式、包含关系、计数、失败集合与来源校验，不需要重新训练。可以追加 official、R3 或 controls 仅核对指定队列。验单例可执行以下命令。

    & $py -c "from verification.replay import audit_case; print(audit_case('4-64',123))"

## 在新目录从头复建

保留正式批次。将本目录的 scripts、proofs、verification、tests、configs、environment、PROTOCOL.md、upstream 下树 JSON 和 tests 需要的 results/position-witness.json 拷到新的工作目录。保留已有 data 和 upstream/code 可完全离线。空环境按[依赖说明](environment/README.md)创建 .venv。缺少作者工件时，下面前三个 Python 命令从固定提交下载及校验所需归档。解包不执行仓库安装脚本。

    New-Item -ItemType Directory -Force data,models,results,logs,figures,upstream | Out-Null
    $py = '.venv/Scripts/python.exe'
    & $py -m scripts.artifacts
    & $py scripts/unpack.py
    & $py -m scripts.fetch
    & $py -m scripts.extract
    & $py -m scripts.cache
    & $py -m verification.reference
    & $py -m tests.compare
    & $py -m unittest discover -s tests -v
    & $py -m scripts.base --limit 1
    & $py -m scripts.strategies --limit 1
    & $py -m scripts.base
    & $py -m scripts.train --limit 1
    & $py -m scripts.train
    & $py -m scripts.base train-4-64
    & $py -m scripts.strategies 4-64 train-4-64 5-64 10-64 10-128 20-64
    & $py -m scripts.replicas
    & $py -m verification.replay
    & $py -m verification.enumerate_numpy
    & $py -m scripts.summary
    & $py -m scripts.figures

出现异常立即停下并保留记录。按原批次、原命令恢复，已有模型或结果先校验再复用。最小恢复单位是单模型。每次重算会产生不同计时，源文件与模型、NPZ 及 JSON 的摘要绑定。不要用旧计时表和新批次混合。最后的 scripts.audit 专门验收本次工作目录中的归档，依赖本次运行日志文件名。诊断命令如下。

    & $py -m scripts.boundary
    & $py -m scripts.contrast
    & $py -m scripts.deviation --fetch

## 表与证书

- 官方、同配置重训、额外两种子分别使用 official、R3 和 controls 前缀。独立重训的 123 复用先行批次记录，另外 150 个模型按作者清单顺序。官方原始缓存汇总只见 [cache.csv](results/cache.csv) 与 [缓存报告](reports/CACHE.md)。
- [逐模型表](results/official-models.csv)和[60 行表](results/official-summary.csv)保留实际结果与论文数值。各组如何选择见 [groups](configs/groups.json)。[策略目录](results/official-catalog.csv)按配置和 0–101 编号列出，0 为评估槽位，扩展使用均匀样本。1 为 Cubic，2–101 为误差策略 × 直达路径 × 注意力处理。完整标签顺序见 [strategies](configs/strategies.json)。
- [逐对差异](results/official-paired.csv) 的 delta_pp 是本机减缓存的百分点。status 先区分估计量，再看有无不同的明确整数计数，其余按概率绝对误差 1e-7 判断。不能从长域浮点 CSV 推断精确整数相同。inclusive 是按闭区间全部取值计数的诊断。它也按固定策略分别核验。
- [成本](results/official-cost.csv) 的时间单位为秒。base_bytes 是含失败集合的压缩文件，sub_bytes 是 100 组 gap 与接受表的合并文件。模型权重见 models。results/base 的 JSON 含完整基线、示例、计时和指纹。NPZ 的 mask 按末轴 unpackbits(count=V) 得 [q,m,n,t]，n 不含查询，n=0 取 t=m 标记，failed 是所有严格失败序列或抽样错例。results/strategies 的 NPZ 保存 [策略ID−2,q,m,c] 的搜索 gaps 与 accepted，0 代表不接受，正数为所需最小 gap，c 含查询。JSON 的 raw_count 为原规则候选计数，checked_count 为独立核验后的原口径，inclusive_count 为修正计数。
- 发布必须经过 [stable.check](verification/stable.py) 与 [子立方复查](verification/subcheck.py)。构造和首检不能单独作最终依据。证书保护的是数值评估下的输出规格，未形式化 IEEE 754 运算。[诊断](reports/DEVIATION.md)、[抽样问题](reports/SAMPLING.md)、[后续选题](reports/GAPS.md)各自列出证据边界。
