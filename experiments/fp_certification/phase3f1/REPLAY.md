# 复现 3F.1 审查

所有命令均在项目根目录用 PowerShell 执行。本次审查只读 [3F](../phase3f/README.md)、[3E.2](../phase3e2/FINAL_REPORT.md) 和本目录中已保存的结果。没有训练入口。

## 快速校验

```powershell
python -B -m experiments.fp_certification.phase3f1.verify
```

要求 Python 3.11 或更高版本和完整相邻目录。快速入口只用标准库，检查源清单摘要、审查文件、相对链接、关键整数关系、逐模型曲线与证据数。它不重新执行原始矩阵。`--review` 跳过本轮清单的一致性检查。`--seal` 只能在还没有清单时首次创建。清单用于发现后续变动，不构成盲态、实验注册或外部审稿。

## 全量只读重放

```powershell
python -B -m experiments.fp_certification.phase3f1.replay --workers 7
if ($LASTEXITCODE -ne 0) { throw '3F.1 replay failed' }
python -B -m experiments.fp_certification.phase3f1.verify
```

本次环境为 Windows x64、Python 3.12.10、NumPy 1.26.4、psutil 7.2.2、MinGW-w64 g++ 13.2.0、MPFR 4.2.1 和 GMP，使用 C++17 及 128 位整数扩展。建议保留单线程数值后端。多进程并行只服务于批量复算，未用作时间基准。`--workers` 允许 1–8，内存较少时降低。C++ 可执行文件和库只在系统临时目录中编译。不同平台、数学库、编译选项和压缩格式没有得到跨平台一致性承诺。完整回放需要数分钟或更长。

只重放一个部分时，可指定 `--section finite`、`--section numeric` 或 `--section whole`。每个重放模块首先重算，然后和已归档输出逐字节对照。若确需从零生成，仅在本目录数据尚不存在的单独工作副本中为 `replay` 加 `--save`。存在不同内容时会报错，不覆盖。不要给上阶段的核验命令加写入选项。

## 先前阶段的完整性

```powershell
python -B -m experiments.fp_certification.phase3e2.analysis.release
if ($LASTEXITCODE -ne 0) { throw '3E.2 inventory failed' }
python -B -m experiments.fp_certification.phase3e2.analysis.validate sources
if ($LASTEXITCODE -ne 0) { throw 'source binding failed' }
python -B -m experiments.fp_certification.phase3f.integrity --check
```

实际复核的 3E.2 清单包含 46,829 个对象，2,222,404,263 字节，SHA-256 为 `7295c1bd68f53028e0400899a5339b4dc6ce527c50af2facba353de150aad224`。11 项源核验均通过。3F 清单有 621 个对象，4,021,504 字节，SHA-256 为 `b85f3c7f8cdbfa01dca997d650bf3f1e1a6cfc97676e717a77bd8dfebedef3ba`。这些只读命令和本轮复核脚本独立运行。

## 每个结果的用途

| 执行部分 | 源码与回执 | 复查对象 |
|---|---|---|
| finite | [finite.cpp](finite.cpp) · [结果](data/finite.json) | 枚举排列、接受字、边分组、P1 的必要类型、位置松弛、取等与边界反例。`order_word_checks` 是对应排列、系统和全部字的笛卡儿积规模，程序按合法子字跳过冲突字。 |
| finite | [upgrade.cpp](upgrade.cpp) · [结果](data/upgrade.json) | 释放被合并的必要拒绝位，独立算带名子集语言。 |
| finite | [geometry.cpp](geometry.cpp) · [结果](data/geometry.json) | 独立第一刀递归、匹配尺寸 DP、偶数临界值与奇数式。 |
| finite | [boundaries.py](boundaries.py) · [结果](data/boundaries.json) · [stress.py](stress.py) · [结果](data/stress.json) | 阈值切分、分布半径、稳定性界、固定序与可变序的差别、极小图和低位倍数。 |
| finite | [information.py](information.py) · [结果](data/information.json) | 穷举未决点的全部补全，比较最短证明、逐项删减和最坏查询。 |
| finite | [language.py](language.py) · [check_curves.py](check_curves.py) · [结果](data/curves.json) | 不用原来的交换类和相反方向 DP，按标签替换、支配字及连续拒绝批次重算。 |
| numeric | [constants.py](constants.py) · [结果](data/constants.json) · [s1.py](s1.py) | 检查指数区间、幅值、强制出现极值和有理投影。 |
| numeric | [ordered.cpp](ordered.cpp) · [machine.py](machine.py) · [templates.py](templates.py) · [结果](data/templates.json) | 稠密有序图、正确舍入初等函数、全参数模板的分类和双向下界。 |
| numeric | [residuals.py](residuals.py) · [结果](data/residuals.json) | 剩余 256 根的全部输入，逐条符号、支持和真实负例摘要。 |
| numeric | [point_truth.py](point_truth.py) · [结果](data/point_truth.json) · [attacks_fp.py](attacks_fp.py) · [变异](data/attacks_fp.json) | 独立整数图，检查未决点和最高并列。反号和改图只在模拟错误的分支中执行。 |
| numeric | [recovery.py](recovery.py) · [结果](data/recovery.json) · [measure.py](measure.py) · [结果](data/measure.json) | 商状态真值、交换关系、逐档见证、最小反事实、任意测度与额外记录。 |
| numeric | [census.py](census.py) · [结果](data/census.json) | 所有短域非正 ID、排序接受集合与双向掩码，重算原有四项分解。 |
| whole | [panel.cpp](panel.cpp) · [panel.py](panel.py) · [结果](data/panel.json) | 所有原始模型的投影表、分数包络、有向整数最值、已给的三个顺序与反证。 |
| whole | [bridge.py](bridge.py) · [结果](data/bridge.json) | 重新生成原始判定位和反向表，再筛出所有需要进一步核验的根。交叉比较已保存的候选、绝对预算曲线与最大间隔。 |
| whole | [rest.cpp](rest.cpp) · [complement.py](complement.py) · [结果](data/complement.json) | 直接生成没有被满档正证接纳的短域输入并执行稠密图，待全部模型生成完毕，再打开历史真值逐项比对。 |

JSON 中集合掩码的最低位代表符号 0。秩字最低位代表第 1 秩。负输入的点掩码按位置副本在外、字典序低符号词在内编号，`information.py` 的 `root` 给出具体顺序。`data/bridge.json` 的大整数应由任意精度整数解析，表格软件直接打开可能丢失低位。代码用于本次受限档案的数学审查，未提供面向不可信任意文件的生产级检查器。
