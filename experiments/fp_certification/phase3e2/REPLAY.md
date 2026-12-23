# 复核、成本重建和故障恢复

所有命令都在项目根目录运行。原始环境为 Windows、Python 3.12.10、NumPy 1.26.4、psutil、CPU PyTorch、GMP/MPFR、MinGW-w64 g++ 13.2.0，原生程序另需 AVX2、POPCNT 和有符号 128 位整数。交互对照的布局测试需要 Playwright 和本机浏览器内核。完整版本、编译参数、锁、随机派生和硬件设置见 [主协议](configs/PROSPECTIVE.md)、[计时规范](configs/SPEED.md)、[冻结文件](configs/PROSPECTIVE.lock.json)及每批 build 记录。字符串令牌、负零、舍入、指数和最大类的解释以 [严格图](../PROOFS.md) 为准。

## 1　只核对，不训练

在有原始模型、发布证据和本轮归档的工作区中，先用标准库重算目录清单。文件级校验成功后，再运行需要依赖库的语义核验。脚本使用 `-B` 避免生成字节码，不要使用会移除断言的优化选项。默认不会主动覆写已有记录。

~~~powershell
python -B -m experiments.fp_certification.phase3e2.analysis.release
python -B -m experiments.fp_certification.phase3e2.analysis.links
python -B -m experiments.fp_certification.phase3e2.analysis.validate sources
python -B -m experiments.fp_certification.phase3e2.analysis.validate main
python -B -m experiments.fp_certification.phase3e2.analysis.validate other
python -B -m experiments.fp_certification.phase3e2.analysis.validate math
python -B -m experiments.fp_certification.phase3e2.analysis.validate final
~~~

- [目录清单](INVENTORY.json) 绑定相对路径、文件大小和 SHA-256，排除自身、解释器缓存和测试缓存。它检测建表以后的修改。公共时间戳和外部签名不在信任链内。源文件、压缩证据、权重与二进制数组按原字节保留。转移到异机时注意 Git 的换行转换。`analysis.release` 对多余文件也会报告差异。
- [验证脚本](analysis/validate.py) 展开每一组实际命令。`sources` 重核旧快照、旧发布和各实验源锁。`main` 复算历史、两种完整主表、短域扫描汇总及图表。`other` 读取补充统计、空表修正、整数积分回归。`math` 检查抽象矩形、未知预算博弈、权重扫描、格点与数值证据。`final` 比对后缀试验和跨批次首训账目。
- [跨队列审计](analysis/cohorts.py) 对每份模型从七矩阵底层位串恢复规范整数签名，核输入张量、训练日志、首次尝试、基种子、四条派生流和各批计数。修订前已训练的权重与修订后的同一份逐字节比较，只算一次。总域数量仅是核验工作量。长域没有全扫描字段。
- [独立计时审计](analysis/review_timing/README.md) 从原生包重新物化所有失败 ID，再按每模型合并重复，独立计算精确符号检验及 Holm。运行 `trial.metrics` 只读既有计时，不会重复 320 对完整时钟测量。同一构建批摊销和仅一方安装两种费用情景须另看。

这些程序在完整归档上使用。若在空目录调用某些汇总脚本，它们会按原设计尝试创建首次输出，届时不属于只读复算。完整检查最好保留原目录的无改动副本。个别工具会在系统临时目录做短期本地编译。

## 2　按问题深入复核

| 问题 | 入口和证据 | 复核范围 |
|---|---|---|
| 历史 517 | [逐例说明与 SQLite 查询](diagnostics/REPLAY.md) · [恢复归属](results/historical_v2/recovery.csv) | 通过 cohort、seed、input_id 连接。诊断用真值定位的原终端只用于解释，不作为求证入口。 |
| 几何极值 | [独立标量和分轴公式](verification/geometry_review/README.md) · [可执行入口](verification/geometry_review/audit.py) | 逐形状精算，包含不同预算和抽象检查器回归。 |
| 数值和分母 | [原数值研究](numerics/README.md) · [主队列复核](analysis/review_numeric/README.md) · [定向格点](rounding/review/README.md) · [后缀](residue/review/SUFFIX.md) | 保留实际执行、固定误差系数、修改归约次序的不同假设。 |
| 秩分区 | [独立 208 份](analysis/review_rank/REPLAY.md) · [原扩展核](verification/scale_review/choice_results/README.md) | 复算配置、计数、预算和压力样本。 |
| 异质性 | [训练与历史特征](heterogeneity/REPLAY.md) · [独立预测](analysis/review_prediction/README.md) | 完整对照参数、模型预判、几何计数和同基线统计。 |
| 反馈 | [稀疏与私有随机](information/referee/README.md) · [密集整数根](information/gain_review/README.md) · [带权](information/weighted_review/README.md) | 区分审核策略身份与审核输出支持。 |
| 稳健性 | [精确阈值](perturb/THEORY.md) · [独立审稿](perturb/review/README.md) | 同时重放所有行费用，验证临界见证的原图失效。 |

需要重做初始域和部分数学核时，以下命令不以历史真值产生新正证。前三个驱动会重新计算，比对的是计数和数学对象，时间和机器相关字段不要求一致。

~~~powershell
python -B -m experiments.fp_certification.phase3e2.verification.small --full --workers 4
python -B -m experiments.fp_certification.phase3e2.verification.scale_small --full --workers 4
python -B -m experiments.fp_certification.phase3e2.verification.choice_small --workers 4
python -B -m experiments.fp_certification.phase3e2.residue.small
python -B -m experiments.fp_certification.phase3e2.analysis.cohorts
~~~

## 3　生成与恢复的界线

独立完整重演应复制研究环境、源锁和所需历史档案到专门的复算工作区，按版本留存新日志。部署方法只读权重、合法任务域和已付的证明信息。试验可以在封存后读取直接图参考。`--create`、`--write`、`--save`、`--run` 是生成或执行入口，勿用来冒充独立复核。针对既已闭合的数据，以下深度重演可能**新建运行日志**，应在副本中启动。先确认没有中止任务并确保原逻辑核编号可用。

~~~powershell
python -B -m experiments.fp_certification.phase3e2.trial.training --workers 4 --audit
python -B -m experiments.fp_certification.phase3e2.information.supplement --audit
python -B -m experiments.fp_certification.phase3e2.rounding.study --scope new --workers 4 --audit
python -B -m experiments.fp_certification.phase3e2.perturb.study --scope history --workers 4 --audit
python -B -m experiments.fp_certification.phase3e2.perturb.study --scope extra --workers 4 --audit
python -B -m experiments.fp_certification.phase3e2.residue.study --scope development --workers 4 --audit
python -B -m experiments.fp_certification.phase3e2.residue.study --scope test --workers 4 --audit
python -B -m experiments.fp_certification.phase3e2.pairing.repair --scope restored --audit
python -B -m experiments.fp_certification.phase3e2.pairing.repair --scope validation --audit
python -B -m experiments.fp_certification.phase3e2.weighted_trial.experiment --run --audit
~~~

按 [PROGRESS](PROGRESS.md) 中先后次序，主试验依次是锁、首次训练、训练复核、`trial.schedule`、`trial.metrics --before-timing`、单核 `trial.timing` 和 `trial.metrics`。每份模型按登记的种子和身份读取。缺席的首次尝试和已经开始但未闭合的任务分开处理。后一种不得覆盖 attempt、改状态或重训替换。出现异常时先复核权重、源版本、已封存的组件和错误日志，再评估受影响环节。若改了方法，旧结果转为开发，不能当作新确认。这里实际执行过的 [密集队列修订](pairing/ADJUSTMENT.md) 提供一个保留原件、同首训重放和新独立验证的例子。旧 U1 原汇总脚本在空目录字段上会失败，复算请用 `perturb.report_v2`。

## 4　封存后另做的两项压力复核

~~~powershell
python -B -m experiments.fp_certification.phase3e2.analysis.anonymous
python -B -m experiments.fp_certification.phase3e2.analysis.suffix_audit
~~~

[匿名生成](analysis/anonymous.py) 接收全部 183 份历史和主 96 份四位 NPZ 的权重字节。先在工作进程初始化编译器、模型解码器和函数库，随后在求证与重放期间禁止 Python 打开或遍历文件、创建新进程和发起连接。控制进程得到全部摘要后才打开旧证据比对。另有 [独立后缀极值核查](analysis/suffix_audit.py) 读取后缀补充 64 份已封存数据和旧版标量算术，逐项对照整个宽度曲线，重点组另重算全部 64 类。两项默认只读比较，会占用多个本机逻辑核数分钟。它们不是计时实验的一部分。用于位级算术的源程序和独立数值论证各有信任边界，没有以文件事件监视代替算术证明。

## 5　免编译的交叉对账

~~~powershell
python -B experiments/fp_certification/phase3e2/analysis/headlines.py
~~~

此命令仅用 Python 标准库。它联结旧 517 项原表、诊断和实际证据的三元键及精确裕量，再从逐模型 CSV 复算时间比、覆盖差、原始 F4 的零翻转、后缀窄预算和全部权重数。它不能代替逐层重建和硬件算术核查。
