# 主队列秩审计的复核顺序

只读 `results/confirm_v1/measurement.json` 对应的训练、已封存证明和 `before_timing`。没有读取主计时数据、补充模型或其他队列的实验结果。所有新增回执都在本目录。输入总表 SHA-256 为 `30cb4dffa20f6e00a1ff43f9dae0d371a87a6abc9d8a89361a75b8342ec5ed24`。[二次摘要](summary.json)的 SHA-256 为 `eb7c7f2080fa2333cb8ff06435274ef9130c0bacca912ed094762dac97d96ad3`。

## 1　记录和交叉关系

- [输入绑定](source.py)从逐任务状态和结果摘要出发，核对训练、位串、七矩阵摘要、判定图、形状、查询行、封存顺序及相应原始证书。权重换算至 $2^{-149}$ 网格整数并比较规范排序 JSON 摘要。208 个权重摘要互异。[字节布局](layout.py)独立对原 SCALE 和 CHOICE 序列解压、核长和核对哈希。轨迹的行标顺序为末位 $q$、目标 $m$、低数 $n$、秩。
- [方向判据复建](directions.py)只使用原有的 [S1 表准备](../../scale/engine.py)、[旧独立动态核](../../verification/choice.cpp)及其依赖。每份权重从头重建 S1 共同缩放、投影和定点区间，逐方向复查每根的同符号可证性、双符号限制、兼容度及升序最迟位置，在 N、C、P 的每个提交顺序上逐秩核验。验收函数独立于提议器，不重做排序搜索。共享旧算术构表和检查代码的事实限制了独立性。这次没有重新从权重推导 M 的所有数值边界，也没有重算两种排序的逐格精确 F3 差值。它们的组合计数来自签名验证后的标志。主队列已记录的每模型格点收紧数以 `tightened_declaration` 单列，不能只凭通过位验证收紧量。
- [SCALE 审计](rank_audit.py)在两种全序下分别以 $\binom{K-1}n[r^n-(r-1)^n]$ 计每个非空秩，$n=0$ 每根另计一项。复查整根与分秩的信号、联合及分离覆盖。对每条最大正段，按相邻零段数收费。单价、双价质量分别降序取前缀和 $P,Q$。在全局预算 $b$ 下，独立求 $\max_j(P_{\min(u,b-2j)}+Q_j)$，其中 $u$ 为单价项数，$0\le j\le\min(v,\lfloor b/2\rfloor)$，$v$ 为双价项数。相邻差非增，因为增加一个双价项的收益下降，少买至多两个单价项所放弃的收益上升。逐点二分寻峰，与封存奇偶链的对应最优点比对。没有从两个价值序列反解所有同分项目的具体先后次序。
- [逐根预算审计](ordered.py)和[独立位置 DP](position.py)复核每个升序 `caps`。若同符号成功集合为 $A$、其余为 $B$，成功者双符号兼容度的升序为 $d_i$，则 $u_i=i+d_i$。在已提交秩向量和 $u$ 上分别计算 C3。使用此前独立审稿的 [128 位代码](../../verification/scale_review/choice_dp.cpp)按从右到左的位、已取数和已用切口三项递推，另枚举最佳连续段和两端双段的长度核对。聚合时以 Python 整数相乘和相加。DP 内如有多个质量相同的最优字，选数值较大的位掩码，最低秩对应最低位。这是独立见证的确定规则。N、C、P 之间的同分仍依次选取。原包只记有限预算计数的部分不能视为已提交唯一的具体排列。
- [独立样本](samples.py)使用 Python 整数线性变换，逐乘逐加分别舍入，保留渐进下溢，平方根以整数中点比较，除法以余数和奇偶比较。对移位指数先将自变量绝对值除以 256，交错级数尾放在 $[0,1]$，逐步向外舍入并平方八次。仅两个端点舍入相同时采用。所有样本均复查最大竞争类及精确有符号差。另按每个样本的实际输入重算 N、M 状态以及 N、C、P、选优的全部分类。均匀样本和压力样本分开记录。短域只读原失败 ID 列表而没有再次枚举全部输入。其余秩组的“纯”依赖原失败 ID 无遗漏。
- [一刀和两刀的支配性](bounded.py)仅在 $n\ge2$ 且 $0<|A|<m$ 的根上补做。先用闭式位置枚举再核对独立 DP 的遗漏根数。两刀达计数上限仍须 C1 全档可达且完整字翻转不超过两次，才可普遍支配。一刀必须保留所有 $A$ 纯项。若接纳的后缀长度为 $|A|$，则 $A$ 均孤立。若接纳前缀恰为全部 $A$，则 $A$ 内全过，另须排除任何孤立点。二元兼容度不满者一定不是孤立点。$n=2$ 时各对足够。$n>2$ 时，任何全档候选最后一位通过，都已证明至少有一个孤立点。其余 21 个未决定根由 [单独末秩核验](isolated.py)重新生成定点项，逐一强制末符号出现并枚举其位置，另取其余位置最小项，验证最终均无孤立点。这里的阻塞证据全含至少三种低符号。只检查已证策略的包含用一、二元签名即可，确定秩是否安全则不是。
- [汇总](aggregate.py)按模型、权重与原输入回执联结。所有主表净差、均值、中位数、极端值、胜平负和至少 0.1 个百分点数与 `before_timing` 对照。未重新构造置信区间或修改原统计规则。结构预算限于切口数，时间、编译费和峰值仅摘取封存记录并核对字段。

## 2　回执阅读

[逐模型 CSV](models.csv)中的 `checked_informative` 使用严格非平凡口径。`exposed` 仍为原口径。`b1_`、`b2_` 和 `bfull_` 的 `lost_N`、`added_N` 来自与 N 的实际输入交集。若两个候选的最晚标签分别为 $x,y$，其对应前缀交大小为 $c$，则二者必须各出现在这个交中。若两者相同，约束贡献 $c^n-(c-1)^n$。否则要求两者都出现，贡献 $c^n-2(c-1)^n+(c-2)^n$。再乘低位置因子。若签名已经确认包含，直接取 N 的全质量。

[逐模型示例](counterexamples.json)中 `general` 记录各比较臂的首条遗漏见证，`finite` 独立给出达到有限上界却有遗漏的首个根，留存原序、移动后次序、原通过位置、选取位置、分数和具体低值输入。下标依次是 N、C、P、M，从 0 开始，$q,m$ 为 token 编号，秩从 1 开始。`finite_*_unknown` 表示第一轮几何分类未能决定的项，`from_raw` 记录从权重补齐的普遍支配项。摘要最终统计的 `universal` 已合并两轮。长域整数计数不可用二进制浮点导入后再比较。

## 3　执行

在工作区根目录，使用原环境的 Python、NumPy、支持有符号与无符号 128 位整数的 g++ 和 GMP。程序会检查进程 CPU 亲和性，复核使用三个单线程工人，分别绑定 10、13、16。以下顺序命令可逐项复算，任一已有二次回执内容不同即拒绝覆盖。单项运行示例用一个已分配的 CPU，命令在单独的 PowerShell 进程中执行，避免改变工作 shell 的亲和性。

```powershell
$root = 'experiments/fp_certification/phase3e2/analysis/review_rank'
$old = [System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity
try {
    [System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = [IntPtr]8192
    foreach ($module in 'samples','rank_audit','ordered','directions','bounded','isolated','aggregate') {
        python -B "$root/$module.py" --cpu 13
        if ($LASTEXITCODE -ne 0) { throw "$module failed" }
    }
} finally {
    [System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = $old
}
```

原分片分别在 `ordered` 和 `directions` 用 `--parts 3 --shard 0/1/2`，`bounded` 用两片，`isolated` 用三片。脚本写入 [arithmetic](arithmetic/)、[rank](rank/)、[orders](orders/)、[directions](directions/)、[bounded](bounded/)、[isolated](isolated/) 各自的二次回执。重跑脚本编译生成的临时文件局限于本目录。不得在主计时期间将审核秒数当成新的主实验测量。

**检查器调试记录。** 首次试拼表时，零个联合专有组的模型缺少稀疏计数字段，改为显式补零。首次追加有限档分类时漏选机制序数组的一维，第一份模型即失败，见[原始失败行](failures_bounded.jsonl)。修复后全部 208 份重新执行该检查，与初次独立的位字 DP 所得遗漏计数一致。这两次均发生在二次审计器开发中，未修改任何主记录。
