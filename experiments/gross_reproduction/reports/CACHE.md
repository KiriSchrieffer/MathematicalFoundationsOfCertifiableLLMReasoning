# 论文表格与官方缓存核对

**Max-of-4 表 1 的 12 行均值与总体标准差均可从作者的逐模型数据恢复。** 五张表共 60 行，57 行的两个统计量均在印刷末位半单位以内。余下三行属于极小的 SVD-only 结果，保留原数及格式差异。这项检查为 R1，只核对已有输出与统计口径。它不证明原始下界有效，也不计入本机重新运行的模型数量。

## 如何复核

在实验目录已有下载数据及导出权重后运行以下命令。第一条只在缺失时生成分组和结果，已有文件须逐项一致。第二条只读复核，任何源 CSV 摘要、种子、模型指纹、策略集合或结果不符都会报错。

    .\.venv\Scripts\python.exe -B scripts/cache.py
    .\.venv\Scripts\python.exe -B scripts/cache.py --check

原始输入为 [data](../data/) 中的 20 份 CSV。按 [fetch.py](../scripts/fetch.py) 从[作者数据仓库](https://github.com/JasonGross/guarantees-based-mechanistic-interpretability-data)读取，下载时逐一验证 Git blob，完整提交号、blob 和 SHA-256 见[下载日志](../logs/fetch.log)。用于 CSV 的四个上游版本号前缀依 \(K=4,5,10,20\) 为 0db8fcc9、5e0db79e、3e87aa6b、ae322dd1，两个 \(K=10\) 设置共用版本，文件名区分词表。

[核验脚本](../scripts/cache.py)独立重算 20 份 CSV 的 Git blob、755 条训练记录中的模型种子和数据种子，对照相应模型清单与导出文件 SHA-256。五种设置各含 151 个种子，每个种子恰有 1 条评估、1 条 Cubic 和 100 条互异的 Sub-cubic 数据，合计 **77,010** 条评估及证明记录。验证每条归一化分数与同模型基线之比、Cubic 计数与域大小的比值、Sub-cubic 总域大小及丢弃比例。对 Max-of-4 另核对正确数加错误数、穷举准确率和每个下界不超过穷举值。所有种子参与统计。

这些核对不能从保存的小数反推任意长整数。尤其 \(K=10,V=64\) 的部分 Cubic 计数在 CSV 中采用浮点科学计数法，比值一致时末几位整数仍可能丢失。扩展设置的 accuracy 为作者重要性采样估计，num_correct 和 num_incorrect 为未加权样本数，两者之比无法复原带权准确率。参考[官方采样函数](../upstream/code/gbmi/exp_max_of_n/verification/importance_sample_cubic.py)及 [Max-of-K notebook](../upstream/code/notebooks_jason/max_of_K_all_models.py) 的调用。R1 只复核作者导出的估计量及其汇总，未由逐样本权重重新估计。

## 从原文到策略字符串

[论文 v14](https://arxiv.org/pdf/2406.11779v14) 的 Table 1 在第 6 页，Tables 2–5 在第 17–18 页，Appendix B.3 脚注 16 给出逐模型选择规则，H.2 说明组合。另核对了 [v14 的 LaTeX 源包](https://arxiv.org/src/2406.11779v14)，读取时 SHA-256 为 5ebf3568493fc04e29c0332481a9076c7eec2dc6dc32b4df082c61cdac1f90bf。4-results-table.tex 给出行名，perf-numbers-defs.tex 第 114–137 行指定各行策略，perf-numbers-header-defs.tex 第 84–97 行将其展开为前缀 Subcubic 与后缀 OnlyBestAccBoundPerSeed 的统计键。第 114 行已注释掉的旧单策略未使用。

[上游配置](../upstream/code/gbmi/exp_max_of_n/verification/__init__.py)第 717–743 行给出三个枚举轴。[固定长度 notebook](../upstream/code/notebooks_jason/max_of_4_all_models.py)第 1838–1976 行与[扩展 notebook](../upstream/code/notebooks_jason/max_of_K_all_models.py)第 2807–2960 行分别按 leading_complexity 和 subcubic_group 筛选，再按种子取 accuracy-bound 最大值。[统计函数](../upstream/code/gbmi/analysis_tools/utils.py)在等权情况下取总体标准差。给定行 \(r\) 的候选集 \(T_r\)，先取 \(a_{s,r}=\max_{t\in T_r}b_{s,t}\)，再对 151 个种子取均值和分母为 151 的标准差。表格采用原始下界，图中以模型准确率归一化的 \(b/\bar s\) 是另一个量。选出最大下界涉及额外搜索，单个获选证书的核验成本不能代表搜索成本。

每种字符串由 EUPU、Attn、AttnErr 三段组成。为便于复查，下表的 EU 全维指 GlobalMaxDiffExact 与 MaxDiffExact 两种，简化指 MaxDiff、MeanQueryMaxDiff、SvdQueryMaxDiff 三种。QK 全维指 ExactEqkeMaxDiffExact 与 MaxDiffExact，低秩指五种非递归的 Svd、MaxDiff、MeanMaxDiff、MaxDiffSubproduct、MeanMaxDiffSubproduct，递归指三种以 Recursive 结尾的误差界。Attn 有 MeanQueryDiff 与 DropAverageQueryPerOutputLogitReasoning 两种，表中简写为 Mean 和 Drop。完整原始字符串见[分组表](../configs/groups.json)。候选集合彼此重叠，不能将各行个数相加作为策略总量。

| 键 | 表 1 的选择规则 | 候选数 | R0 论文 | R1 复算，均值 ± 总体标准差 |
|---|---|---:|---:|---:|
| Brute | 全输入准确率 | 1 | 0.9992 ± 0.0015 | 0.999152 ± 0.001477 |
| Cubic | 分组证书 | 1 | 0.9531 ± 0.0087 | 0.953067 ± 0.008706 |
| SubCubic | EU 或 QK 至少一个全维，Attn 任意 | 52 | 0.702 ± 0.033 | 0.702415 ± 0.032814 |
| NoMean | MaxDiffExact、Drop、ExactEqkeMaxDiffExact | 1 | 0.349 ± 0.080 | 0.349475 ± 0.079891 |
| LowQK | EU 全维，QK 低秩 | 20 | 0.675 ± 0.035 | 0.674878 ± 0.034911 |
| SvdQK | MaxDiffExact、Drop、Svd | 1 | 0.284 ± 0.072 | 0.284103 ± 0.071633 |
| LowEU | EU 简化，QK 全维 | 12 | 0.633 ± 0.062 | 0.632839 ± 0.061704 |
| SvdEU | SvdQueryMaxDiff、Mean、ExactEqkeMaxDiffExact | 1 | (3.38 ± 0.06) × 10⁻⁶ | (3.378518 ± 0.055885) × 10⁻⁶ |
| LowBoth | EU 简化，QK 低秩 | 30 | 0.610 ± 0.060 | 0.609549 ± 0.060475 |
| SvdBoth | SvdQueryMaxDiff、Mean、Svd | 1 | (3.38 ± 0.06) × 10⁻⁶ | (3.378518 ± 0.055885) × 10⁻⁶ |
| QuadQK | EU 全维，QK 递归 | 12 | 0.316 ± 0.037 | 0.315511 ± 0.036916 |
| QuadBoth | EU 简化，QK 递归 | 18 | 0.283 ± 0.036 | 0.283220 ± 0.036431 |

三个会改变结论的聚合细节如下。

1. 在 Max-of-4 上，若给所有种子共用表现最好的单一策略，得到 0.692562。它采用 MaxDiffExact、Mean、ExactEqkeMaxDiffExact。与 NoMean 的 0.349475 比较才是固定另外两轴的消融。若用 0.702415 对比，差值还包含逐模型选策略的收益。
2. 对 Max-of-4，全部 100 种取最大也得到 0.702415。五种设置中唯一能区分两种规则的案例在 [10-128-subcubic.csv](../data/10-128-subcubic.csv) 的 seed 24144。EU 与 Attn 固定为 MeanQueryMaxDiff 和 MeanQueryDiff，52 种内以 MaxDiffExact 得到 0.5588512789910967，全 100 种内以 MeanMaxDiffSubproduct 得到 0.5593397871618695。两种汇总均值分别为 0.62155404 与 0.62155728，在 Table 4 都显示 0.622。只看印刷均值无法判定分组。
3. SVD-only 三行的 Attn 选择不同。对于 seed 123 的 Max-of-4，SvdEU 的 err-upper-bound 为 0，accuracy-bound 却只有约 \(3.46\times10^{-6}\)。该误差列对应所选注意力误差处理，不能据此声称所有路径的误差为零。

## 扩展实验与印刷精度

下表中每组均有 151 个模型。扩展评估每模型样本数由 CSV 的两个计数相加得出。下界是作者计算的证明结果。R1 核对均值按概率单位表示。

| \(K,V\) | 每模型样本数 | 重要性采样均值 | Cubic 原文 | Cubic 复算 | SubCubic 复算 | LowQK | LowEU | LowBoth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5,64 | 5,517,815 | 0.999044 | 0.941 | 0.941154 | 0.705379 | 0.681522 | 0.648609 | 0.628414 |
| 10,64 | 6,921,034 | 0.998800 | 0.914 | 0.913840 | 0.674440 | 0.656940 | 0.639349 | 0.624877 |
| 10,128 | 55,301,770 | 0.997233 | 0.882 | 0.882283 | 0.621554 | 0.593885 | 0.606885 | 0.594553 |
| 20,64 | 7,874,308 | 0.995320 | 0.884 | 0.884457 | 0.561210 | 0.546857 | 0.537675 | 0.525958 |

[完整 60 行](../results/cache.csv)逐项保留 R0、R1、均值差（百分点）、极值和严格印刷精度标记。以下三行的均值超出按字面末位半单位计算的范围，前两行的标准差也超出。

| 设置及行 | R0 | R1 | 原始表中最大值所在种子 |
|---|---:|---:|---:|
| 10,64 SvdEU | (0 ± 100) × 10⁻¹² | (9.486 ± 116.174) × 10⁻¹² | 19451 |
| 20,64 SvdEU | (1.0 ± 6.0) × 10⁻⁴ | (0.690 ± 5.835) × 10⁻⁴ | 16197 |
| 20,64 SvdBoth | (1.0 ± 5.0) × 10⁻⁴ | (0.574 ± 4.963) × 10⁻⁴ | 3284 |

v14 的表格源码为这两类 SVD 行指定了特殊的数字格式参数。若先按标准差的一位有效数字确定精度，再让均值舍入到同一位置，三行均与印刷数值相容。这是格式解释，未重新编译原论文。保留严格标记为假和原始数据，避免把接近零的正值直接等同于零。目前未见这些显示差异改变主要结论的证据。
