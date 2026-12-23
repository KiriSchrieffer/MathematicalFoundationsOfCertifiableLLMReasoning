# Phase 2A 进度

2026-12-12 本机。旧知识库与 Max-of-K 全部只读。已读指定十份材料，核对旧协议、模型指纹及检查器接口。Windows 11，24 核 CPU，torch 2.6.0+cpu。已运行 git status、Get-CimInstance、python -m pip list、python -m venv --system-site-packages .venv。原生 Git 连接失败后经 GitHub API 与 codeload 取得两个树及主库归档。arXiv v14 已下载并用 pdftotext -layout 提取。见 upstream/ 与 environment/。事前标准见 PROTOCOL.md。

计划 A 查源码、种子与公开工件，数学精读和小测。B 绑定官方权重或按原设置训练。C 建立流式全枚举。D 独立逐组复核 Cubic。E 核低秩目录及逐项下界。F 扩展、汇总、误差与质审。未运行正式实验。恢复先查本文件末尾和 logs/。

### A 及 B–D 小测

- 精读组已读 v14 正文及 A–H，详见 reports/MATH.md。作者两个树、数据子模块和经 Git blob 校验的源代码到位。按 README 运行 scripts/unpack.py、scripts/fetch.py、scripts/extract.py，见 logs/fetch.log、extract.log。755 份 E/P/Q/K/V/O/U 通过架构、零偏置及 reseed 核验。下载 db 约 370 MB，静态解析，不执行 pickle。R1 表和 R2 本地评估分开。
- 运行 python -m verification.reference。截取 8 词表及合成例核对官方函数，Cubic 每项误差至多 3.6e-15。发现原版 cached 平移及负残差问题。保留 results/shift.json、witness.json。python -m scripts.base --limit 1 对五种配置的 123 种子进行小测，5 个 Cubic 与公开数相符。Max-of-4 逐项枚举 16,777,216，正确 16,732,067，Cubic 15,729,799。扩展只采样。
- logs/pilot.log 分项秒数，进程峰值约 100 MB。按每种配置一份外推 755 例约 4–5 分钟、基线压缩结果预计低于 0.3 GB。作者训练每轮 3000 步，本机另小测后扩大。下一步 python -m scripts.base，按 JSON 完成点恢复，同时编写 E，按单模型测试决定覆盖。

### B–D 正式批次与 E 预检

python -m scripts.base 完成 755 模型，151 份全穷举和 604 组独立均匀样本，逐模型 Cubic 生成和复核。logs/base.log 与 logs/pilot.log 记录分阶段耗时，results/base/ 收录原始文件。python -m scripts.train --limit 1 独立训练 123 计 2.75 秒，含准备和评估约 4.5 秒，峰值 279 MB。按 3 个模型约 14 秒，151 个重训约 11 分钟，此处先补齐 3 个预注册重训。python -m tests.compare 校验 10 个跨轴组合小域逐 gap 及接受表吻合。python -m scripts.strategies --limit 1 小测 5 模型约 0.63 秒、峰值 129 MB，外推 755 份约 95 秒，需约 0.5 GB。部分缓存偏差非舍入级，先核对原始 gap 工件。保留 E 小测另档，补充非法 gap 防护后重新启动。

### E、F 正式运行与扩大重训

- 对照发现主仓代码重新搜索与缓存不完全同源。seed 123 的 shared_proof_search 工件使用平均位置居中 OV。调整为按此工件搜索，核验仍用未居中 OV。保留 results/sub 的五份未居中试跑。居中后比较见 logs/compare-centered.log、centered-pilot.log、strategies.log。python -m scripts.strategies 4-64 train-4-64 5-64 10-64 10-128 20-64 已完成所有 755 份官方模型的 100 种候选策略，另有 3 份重训。检查器修正逐项非法 gap 与额外组的数值消去，结果以 results/strategies 为准。一个扩展模型有两组需在 Cubic 外独立动态规划重查。
- python -m scripts.boundary 从公开批缓存恢复错误集合，确认两条不同序列，70 位十进制复算支持本机 FP64 的符号。python -m scripts.cache --check 核对 77,010 条作者数据。发现上游抽样和有符号修正问题，见 reports。对本地极端位置消去反例另加 stable.check，所有正式工件须在发布前重放。
- 前三份重训已完成。按预设的官方种子文件补齐另外 150 份独立 Max-of-4，保留独立控制 124、125。python -m scripts.replicas 串行训练后统一枚举、证明，可按原命令恢复。预计额外 9–10 分钟、100 MB 工件及约 300 MB 工作集。训练和摘要在 logs/replicas.log、models/replica-4-64.json。

### 审计准备

python -m scripts.summary --official 已生成五种模型的全部配对与均值表，python -m scripts.contrast 验证 OV 版本差异，python -m scripts.deviation 对照三组最大偏差，详见 reports/DEVIATION.md。python -m unittest discover -s tests -v 共 19 项通过。新增 scripts/audit.py 与 verification/replay.py，等待重训完成后统一运行，避免与性能批次争用资源。项目其他任务在知识库中产生了新文件，本实验未修改它们。

### 2026-12-12 终审与恢复入口

- python -m scripts.replicas 完成 150 份额外模型训练和评估。与前三份合并，共 153 份重训，官方同清单 151 份，124、125 两个附加控制分开。重训主队列训练阶段 430.1 秒，峰值及各步日志见模型清单。未剔除失败或表现较弱的模型。
- python -m scripts.summary、python -m scripts.figures 形成 R2、R3、控制队列、差异表和五张图。python -m verification.replay 完成全部 908 份模型的逐组重放与文件绑定。python -m verification.enumerate_numpy 对 seed 123 再穷举 16,777,216 项，失败集合完全一致。全批 91,708 份分组证书无隔离组。验证重点和未逐位复原项见 reports/AUDIT.md。
- 原命令恢复试验通过，见 logs/resume.log。python -m scripts.audit 按 review 摘要、日志及汇总表验收，通过报告数表及相对链接检查，SHA256.json 列出 1,222 项顶层摘要。目录含公开数据和环境约 1.3 GiB。初始 contrast.log 的冲突来自同一 seed 两个不同 DBM 路径重名，改为 main123 前缀从主路径另存，见 contrast2.log 及 contrast-final.log。旧未居中计数不纳入结论。
- 15 项核心标准对照见 reports/AUDIT.md。复查用 python -m scripts.audit --check。全量复算建议采用 README 新目录流程。保留历史批次，未经单独实验不推断真实算术、所有浮点执行或任意长度结论。下一研究阶段只给出候选排序和可证伪标准，未自动开展。
