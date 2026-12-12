# D 方向发现与核验记录

日期 2026-12-09。时间段以首次公开计，旧文新版分列。回看经典；最近三年含 2023-12-09–2026-12-09；十二个月从 2025-12-09 起；九十天从 2026-09-10 起。检索内容为公开网页、原文和题录，所列方向是有意采样的证据图，而非召回率可估计的全库查询。

| 方法 | 来源及检索内容 | 结果 |
| --- | --- | --- |
| 经典理论、作者研究轨迹 | Cambridge/原刊、SIAM、Numdam、Rice。查 Eckart Young approximation matrix lower rank、Rathinam Petzold proper orthogonal decomposition、Binev greedy Kolmogorov width、Prud'homme Rovas Veroy Patera reduced-basis output bounds、Chaturantabut Sorensen DEIM and state space error。 | 同一主题识别插值构造、动态状态误差、参数化 PDE 输出误差。核对期刊 DOI 和出版年份。 |
| 后向引文 | [Liu–Qu §3.2 及文末](https://arxiv.org/html/2610.03321v1#S3.SS2)对照 Halko 等。查 [Alman–Song](https://arxiv.org/pdf/2302.13214v2) §1 与参考文献，核对 [Keles 等 PMLR](https://proceedings.mlr.press/v201/duman-keles23a.html)。 | 从近年认证反向补随机后验和复杂度基础，保留 cite 边。 |
| 前向追踪 | 从 Halko、Patera、DEIM 和 SVD-LLM 标题查后续含引文原文。Numdam 的 Grepl–Patera 与 arXiv、Wiley 的 Smetana–Zahm–Patera 做作者链对照。再用 ACL Anthology 核对 SVD-LLM V2。 | 保留同方法扩展，分开新论文与旧版更新。 |
| 跨域检索与相似论文 | 从已收录论文的相关工作条目跨 ROM、numerical linear algebra 和 attention。查询 randomized residual-based error estimators parametrized equations、nonlinear manifold LSPG Carlberg、probabilistic non-intrusive model reduction、Performer Linformer Nystromformer approximation guarantees、Fast Attention Requires Bounded Entries。 | 对照数值界、输出一致性和算法保证；剔除仅硬件吞吐量且无有用对照证据的条目。 |
| 近三年、十二个月、九十天 | arXiv、ACL、OpenReview、出版社公开页。查询 certified low-rank attention rank-error spectral tail 2026 October November December、information limits low-rank certification、recent low-rank Transformer attention a posteriori、LoRA rank error bounds。核对绝对提交日与官方接受版本。 | 纳入 2026-10-02 的 Liu–Qu（九十天）与 2026-08-26 的 Conangla（十二个月）；SVD-LLM 正式版与 V2 用会议库核验。与 C/E 分工去掉重复候选 2611.00585。 |

## 排除与核验边界

- 错误匹配的 arXiv ID 用目标标题再次查询，从各论文题录确认后才录入。没有为低相关的物理学、训练压缩新闻或部署博客凑数。
- DOI 页面解析失败时使用 Numdam、大学作者稿或公开会议库。没有绕过访问限制。出版社的抓取时间、arXiv 月份编号与正式首发日期不互相替代。
- 预印本保留发布状态和冻结来源。数学笔记读取原始章节和公式，实验未独立复跑。出版信息、作者所属机构及新版日期在主源证据不足时为 unknown。
- 未对任何来源声称穷尽。按 [README](../README.md) 中的增量流程复查论文版本、争议状态及引用关系。
