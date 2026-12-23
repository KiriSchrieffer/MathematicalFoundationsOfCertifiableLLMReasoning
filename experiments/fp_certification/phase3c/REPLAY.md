# 独立核验、复跑和代码审计

[本轮报告](README.md) · [数学证明](../PROOFS.md)

## 1　从已保存的证书开始

从仓库根目录运行。核验已有证书需要 Python 3.12、NumPy 及原始 [Gross 权重目录](../../gross_reproduction/models/4-64.json)。无需训练、联网、GPU、C++ 编译器或 MPFR。保留原始文件的字节和相对路径。检查器中的受信清单摘要绑定原始 4-64 模型列表，证书无权指定外部模型路径。

```powershell
python -B -m experiments.fp_certification.phase3c.certificate 123 experiments/fp_certification/phase3c/results/candidates/4-64-123.json.gz
python -B -O -m experiments.fp_certification.phase3c.audit --replay
python -B -m unittest discover -s experiments/fp_certification -p "test_*.py" -v
```

第一条只核对一个模型。成功时输出 `verified`、严格认证数、全域大小及最小申报界。非零退出状态不得发布结果。第二条重放所有三份原始候选，核对源码和归档，重算成员数，并将全部失败 ID 与覆盖集合求交。这里特意关闭 Python 断言，验证运行时检查不会消失。去掉 `--replay` 仅核对已有记录与成员关系。第三条运行 41 项单元及回归测试，依赖原项目的复现数据。

| 受信种子 | 需要验证的候选 | 对应失败 ID |
|---|---|---|
| 123 | [4-64-123.json.gz](results/candidates/4-64-123.json.gz) | [failed-123.npy](results/failed-123.npy) |
| 17194 | [4-64-17194.json.gz](results/candidates/4-64-17194.json.gz) | [failed-17194.npy](results/failed-17194.npy) |
| 1951 | [4-64-1951.json.gz](results/candidates/4-64-1951.json.gz) | [failed-1951.npy](results/failed-1951.npy) |

## 2　重新生成独立结果

```powershell
python -B -m experiments.fp_certification.phase3c.mutations
python -B -m experiments.fp_certification.phase3c.boundaries
python -B -m experiments.fp_certification.phase3c.small --suite full --workers 8 --output experiments/fp_certification/phase3c/small-repeat.json
python -B -m experiments.fp_certification.phase3c.pilot 123 --out experiments/fp_certification/phase3c/pilot-repeat
python -B -m experiments.fp_certification.phase3c.repeat_f0 --workers 1 --out experiments/fp_certification/phase3c/f0-repeat
```

后面三条使用新输出名。若已有同名复跑结果，另选目录或文件名。`pilot` 还需要 psutil、旧输入掩码及记录，支持三个开发种子。`repeat_f0` 在新目录编译并运行三模型数值基线，再与归档失败集合和探针比对。它要求主机支持 AVX2，且 g++ 能找到 MPFR、GMP 头文件和库。本机使用 Strawberry 提供的工具链。请用该入口执行复跑，底层 [exhaustive.py](exhaustive.py) 直接作为模块运行会写到初始结果目录。

## 3　证书契约

[certificate.py](certificate.py) 接收受信权重和不可信 JSON 字节。命令行入口先读 gzip，解压后大小上限 96 MiB。输入字段精确匹配版本、图、规则、维度、格距指数、权重摘要及组列表。拒绝重复对象键、布尔值伪装的整数、浮点字面量、非有限数和未知字段。权重摘要使用七张表的有符号格点整数，正负零视为相同。官方权重文件另以原始 NPZ 摘要绑定。摘要用于核对工件身份，不能证明数值结论。

每组是 `[q,m,n,S,branches]`。组按三元组严格递增，同一三元组最多一次。`S` 是严格递增的低 token 列表。若低位数为零，使用空列表。否则每个元素都须小于 $m$，且集合非空。末位 $q$ 不计入 $n$。每个分支是 `[M,count,lower]`。

- `M` 是最大分数以 $2^{-149}$ 为单位的有符号整数。按数值递增。检查器重建全部非空分支，拒绝遗漏、多余、重复及伪造的分数。
- `count` 是整数路径数。核对各分支成员数、总数及解析公式。重复最大值通过命中位处理，一条序列只属于一个分支。
- `lower` 按 $j=0,\ldots,V-1$ 跳过 $m$ 排列。每个元素是正整数 $l_j$，表示 $l_j2^{-40}$。逐项检查 $0<l_j\le\lfloor2^{40}T_K(n,1)\rfloor$。任何小于一个刻度的正值可能被保守拒绝。初版允许 $2\le K\le32,\ 2\le V\le256,\ 1\le d\le256$，命令行加载器只接受本轮 4-64 官方模型。

候选搜索中分数用顺序 FP32 计算，指数和尾部估计使用普通数值库。约 1% 缩减和近零筛选只服务于提议。独立核验中没有误差容忍阈值。证明规则来自 [PROOFS.md 第 6 节](../PROOFS.md)。未提交的组没有获得任何认证，提交了无效组则整份证明不成立。算术未决和范围检查不通过均禁止认证。真实错误输入由独立穷举另行确定。

## 4　核对数学式和程序

| 证明义务 | 代码与具体检查 |
|---|---|
| 图 F、引理 2 | [arithmetic.py](arithmetic.py) 的 `rn`、`_dyadic` 用整数商余和中点奇偶取舍。对精确操作结果先做范围检查。`up`、`_abs_linear` 与 `_tail_range` 逐项上包络每个乘积和前缀和。对全表执行，可能比单组检查保守 |
| 正确舍入指数 | `_exp_bounds` 对 $y=-x/512\in[0,150/512)$ 做交错级数的 Horner 递推。自区间 $[0,1]$ 逆序应用 $z\mapsto1-yz/k$，交换上下端点并向外取整，再向外平方九次。仅两端舍入相同才返回。四档精度至 1,024 位仍无法确定则报告未决 |
| 分数分支和分母 | [checker.py](checker.py) 的 `_maxima` 以最小可能最大值剪枝。`evaluate` 仅保留 $s\le M$ 的选项，终态必须命中。$M$ 对应有效位置的指数为 1，分母正性沿用引理 3 |
| 式 (5)–(9) | 全词表逐位置绝对值最大值给出 $H$。采用收紧版 $\gamma_l=A^l-1,\tau_l=lA^{l-1}\eta,\omega=0$。初始化提取不随 $q$ 变化的 $B_y^0=AB_o$，`_alpha` 补回 $u|r|$ 及其在读出的项，`_beta` 按位置同时取 $b_{itj}$ 和 $E_{itj}$ |
| 量纲和端点 | 原始整数单位 $2^{-149}$。$r\Delta$ 及相应绝对值项带两个单位因子，$vW_O\Delta$ 及 $Z$ 读出带三个。系数转到同一个二次幂分母 $L$。式 (11) 中端点再引入 $2^{24(K-1)}$，指数引入 $2^{149}$。路径代价以整数求和，最后向下移位对应总分母 $L2^{24(K-1)+149}$。负系数使用上端 |
| 式 (13)–(15) | 低位计数、最大分数命中位是状态。平行边重数乘前驱计数，每个竞争类单独取最小，不要求不同竞争类的最坏 token 一致。空分支按组合不可达判定。检查器不信任生成器的计数、路径或标签 |
| 独立反查 | [small.py](small.py) 从逐层递推的齐次形式按基向量计算另一份精确系数，枚举所有输入，直接递推极端加法链。与闭式及 DP 对照。[audit.py](audit.py) 对真实模型用完整成员掩码计数，与 F0 的 C 顺序失败 ID 求交 |

## 5　证据范围

可由运行记录重查的结论包括字节绑定、实际提交集合、逐组判据、全域错误交集以及注入的拒绝行为。检查器的数学依据依赖 Python 整数和有理数的语义、位串解码、程序执行及上述公式的正确实现。全域数值对照另依赖编译器、MPFR、主机浮点环境。它没有作为分组检查器的前提。未证明所有输入字节上的程序正确性，未验证外部推理框架遵守图 F。
