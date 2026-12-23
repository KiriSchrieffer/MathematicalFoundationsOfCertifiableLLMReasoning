# 版本、复现口径和原文差异审计

**冻结基准**　Jason Gross 等，*Compact Proofs of Model Performance via Mechanistic Interpretability*，[NeurIPS 2024 主会论文集第 37 卷](https://proceedings.neurips.cc/paper_files/paper/2024/hash/90e73f3cf1a6c84c723a2e8b7fb2b2c1-Abstract-Conference.html)，[DOI 10.52202/079017-2523](https://doi.org/10.52202/079017-2523)。[arXiv 版本记录](https://arxiv.org/abs/2406.11779)显示 v1 于 2024-06-17 首次提交，至 2026-12-12 检索时最新为 2024-12-24 的 v14。选择 v14 作为页码与策略映射基准，用正式论文核对论文主张。研究库 ID 为 [ce-gross2024](../../../research_knowledge_base/papers/ce-gross2024.md)。

## 公开工件与对应关系

|来源|读取时 SHA-256|用途|
|---|---|---|
|[NeurIPS PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/90e73f3cf1a6c84c723a2e8b7fb2b2c1-Paper-Conference.pdf)|3a0863284f64b44d00e15567d53b2109bd3ae6c418c972c37d82960cf019e216|63 页，正式发表版，末三页为会议核对表|
|[arXiv v14 PDF](https://arxiv.org/pdf/2406.11779v14)|568e1eea5b62d4a53f600af6f3e3efb6c427cab976c2c3c1b036b66c607c55ce|61 页，正式实验的参考表及定义|
|[arXiv v14 源码](https://arxiv.org/src/2406.11779v14)|5ebf3568493fc04e29c0332481a9076c7eec2dc6dc32b4df082c61cdac1f90bf|只读解包核对 TeX 中的表格宏及生成值，未执行其中脚本|

逐页用 *pdftotext -layout* 提取两个 PDF。对附录每页只按空白分词并去掉末尾单独页码，将 v14 第 $p$ 页与会议版第 $p-1$ 页配对，$p=16,\dots,61$ 的 46 页均一致。另对 v14 表 1、定理 7、算法 3、5、6、7 和图 22 等页面渲染复核。该核验针对文本和选定公式，不推断所有图片像素一致。

|定位|v14 页|会议版页|对复现的影响|
|---|---:|---:|---|
|正文、表 1|1–10，表在 6|1–10，表在 6|表 1 各行的准确率与标准差一致。标题页页脚及段落分页不同，式 (1) 从会议版第 2 页移至第 3 页|
|正文图 4|9|9|v14 图注增加 SVD 拟合 $b/\bar s=0.00020(\sigma_1/\sigma_2)+0.44$、$R^2=0.41$，未改变实验定义|
|作者贡献、参考文献|11，12–15|贡献位于第 10 页，参考文献 11–14|附录整体相差一页|
|附录 A、B|16–26|15–25|扩展表 2–5 取自 v14 第 17–18 页。A.7 的数值边界在 v14 第 22–23 页|
|附录 C、D、E|27–41|26–40|定义、穷举、Cubic，定理 11 在 v14 第 37 页|
|附录 F、G、H|41–61|40–60|gap、低秩与策略。公式疑点在两版本均存在|

[作者配套说明](https://www.alignmentforum.org/posts/bRsKimQcPTX3tNNJZ/compact-proofs-of-model-performance-via-mechanistic)发表于 2024-06-24，可作研究动机和噪声问题的补充。作者 [README](https://github.com/JasonGross/guarantees-based-mechanistic-interpretability/blob/fb5b181d52930127b65a6b412e58263988731fc0/README.md) 另列 [ICML 2024 MI Workshop](https://openreview.net/forum?id=4B5Ovl9MLE) 的早期稿。OpenReview 访问出现验证页面，未据该入口推断早期版本的全部变更。主会 PDF 已含完整 A–H，作者 [代码](https://github.com/JasonGross/guarantees-based-mechanistic-interpretability/tree/fb5b181d52930127b65a6b412e58263988731fc0)、[带数据仓库](https://github.com/JasonGross/guarantees-based-mechanistic-interpretability-with-data/tree/692543e2151a248b94a602b09f3072d4bde03374)及[独立数据仓库](https://github.com/JasonGross/guarantees-based-mechanistic-interpretability-data)分别作为实现与 R1 证据。论文 p.2 脚注的 with-data 分支提示不充分，具体下载对象以树哈希、子模块和[下载日志](../logs/fetch.log)为准。

## 用哪个统计量对照

- 表 1 和表 2–5 每种设置各 151 个模型。主任务为 $64^4$ 全域。扩展四种设置中的 Brute force 行采用作者称为 importance sampling 的估计，FLOPs 是假想全域穷举的成本。扩展估计的两项独立风险见[抽样审计](SAMPLING.md)。
- 核对了 TeX 的 **4-results-table.tex** 第 20–45 行、**perf-numbers-defs.tex** 第 114–137 行、**perf-numbers-header-defs.tex** 第 83–99 行及 **generated/values.tex**。特定策略与按成本分组取最好者混列，主 Sub-cubic 对应前缀 Subcubic 和后缀 OnlyBestAccBoundPerSeed。它是 52 项筛选中每个种子的最大值。图 1 的 28.41% 则采用 SVDOnQK。三个 SVD-only 行的 Mean/Drop 选项不同。详见[逐行宏与 CSV 核对](CACHE.md)。
- 图 3 为归一化 $b/\bar s$，不能直接与表 1 的 $b$ 比较。图 22 标为重印图 3，但 Subcubic 图例分别为 $0.821\pm0.013$ 和 $0.700\pm0.036$。而且对完全相同的非负下界和准确率 $0<\bar s\le1$，逐模型 $b/\bar s\ge b$，故图 3 的 0.700 无法单靠归一化解释表 1 的 0.702。分组、筛选或图表版本需要额外证据。保留原文差异，不把图 22 当作目标。
- 图 1 对 Cubic 标 $O(v^3k)$，表 1 和定理 12 给 $O(v^3k^2)$。前者与极端例数同阶，后者计每例长度 $k$ 的 softmax。按后者评估论文算法，另列实际优化。H.2.1 p.59 印为 $1+1+2\times5\times10\times2$，算得 202。以 p.2 脚注 4、H.2 各轴和代码枚举交叉核对，实际为 $1+1+5\times2\times10=102$。

## 可独立检查的公式问题

以下由本项目核对，未认定为作者已发布的勘误。公式抄写问题、会影响算法的步骤和真实模型上是否误收是三个不同问题。

|定位|可复核的差异及处理|
|---|---|
|图 12 式 (5)，图 13 与算法 2–3|负对数概率需另取负对数。未缩放矩阵进入 softmax 前除一次 $\sqrt d$。用式 (6) 校验，避免函数记号重复缩放。|
|定理 7 p.35 与引理 9 pp.36–37|把纯分数 $(C+Hz_xu_x)/(D_0+Hz_x)$ 交叉相乘，约去正数 $H$ 后最后一项为 $Hz_xz_y(u_x-u_y)$。定理定义多乘了一个 $z_xz_y$。取 $C=5,D_0=H=1,z_x=2,z_y=1,u_x=1,u_y=0$，实际 $7/3<5/2$，印刷比较式却给正号。引理 9 的末步展开可恢复正确符号。[数学笔记 §4.2](MATH.md) 直接以凸组合证明极值，无须使用该比较式。|
|算法 3 p.39 第 23 行|查询值的输出下标印成末位位置 $k-1$，应遍历竞争类别 $j\ne m$。官方 Cubic 取查询对应行的全部非目标输出。|
|定理 15 pp.43–44|印刷的 $r_{T_{\max}}$ 分子取了 $v_{T_{\min}(i)}$。令两类值为 0 和 1，各一份，token 分数相同，位置权重为 1 和 3，位置价值为 0。则真实最大分数 $3/4$，按该分子只有 $1/4$。修正取 $v_{T_{\max}(i)}$，最小侧替换条件也应检查 $T_{\min}$。独立可用注意力质量区间推导，见笔记 §5.1。|
|算法 5 p.44 第 7、27 行|闭区间 $0,\ldots,m-g$ 有 $m-g+1$ 种选择，公式和代码按 $m-g$ 计。少算本身只会降低覆盖。|
|算法 6 p.45 第 30 行与算法 7 p.55 第 32 行|判定选较小注意力端点的条件相反。标量贡献为 $xR+(1-x)Z$ 时，仅在 $R<Z$ 才应选小端点，取 $R=-1,Z=1,x\in[0.1,0.9]$，正确上界 $0.8$，选反会得到 $-0.8$。官方实现按算法 6。引入竞争类后需再检查斜率与均值余项。|
|算法 7 第 33–36 行与官方实现|乘负的注意力余差时，行最大值不再保持上界。见[笔记 §6](MATH.md)和[模型反例](../results/witness.json)。原函数对 16 例声称 7 例，实际 5 例。该反例针对具体规则，未否定定理 18–19 或所有受训模型的结果。|

**上游问题记录**　2026-12-12 用 GitHub 搜索各仓库的所有状态 *is:issue*，主仓返回 21 项，带数据仓库 1 项，数据仓库 0 项。主仓 [#87](https://github.com/JasonGross/guarantees-based-mechanistic-interpretability/issues/87) 记录 Windows 上 ein 测试问题，[#56](https://github.com/JasonGross/guarantees-based-mechanistic-interpretability/issues/56) 记录 Lightning 验证频率问题。带数据仓库 [#6](https://github.com/JasonGross/guarantees-based-mechanistic-interpretability-with-data/issues/6) 涉及 arXiv 上传。未从这些 issue 标题识别出上述公式和实现问题的作者修正。检索范围不能排除其他渠道已有说明。
