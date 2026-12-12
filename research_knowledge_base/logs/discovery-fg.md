# F、G 发现记录

执行日期 2026-12-09，时区 UTC−08。窗口用含端点的 2023-12-09—2026-12-09、2025-12-09—2026-12-09、2026-09-10—2026-12-09 三组日期筛查，基础文献另查。通过联网搜索和原文打开接口，使用 arXiv、ACL Anthology、ACM、IACR、OpenReview、USENIX、作者仓库及官方产业研究站。结果元数据的核验程度以对应 JSONL 的 access/reading 字段为准，未运行大规模训练或第三方 Lean 工件。

| 发现路径 | 零散但可重放的检索语句/来源 | 时间、筛选、保留结果 |
| --- | --- | --- |
| 基础与方法 | `"Proof-carrying code" George Necula 1997`（ACM、作者主页）； `Lean 4 theorem prover CADE 2021`（Springer）； `HyperTree Proof Search 2205.11491`、`LeanDojo 2306.15626`（arXiv、NeurIPS） | 文献不限起点；优先具有清晰可信基础、证明搜索接口和可复查工件的原作。 |
| 基准及局限 | `site:arxiv.org ProofNet miniF2F PutnamBench miniCTX Lean benchmark`；`"Reliable Evaluation and Benchmarks for Statement Autoformalization" site:aclanthology.org`；`VerifyThisBench Joint Evaluation Microsoft` | 从能力分数进入规格保真、评价标准、人类审核与难度迁移，保留最贴合的互补基准。 |
| 90 天正式证明 | `after:2026-09-09 before:2026-12-10 site:arxiv.org formal theorem proving Lean neural verification`；`Learning Lean Feedback for Efficient Proof-Candidate Evaluation on GPUs`；`SemantEq BEq ProofNet 2026`；`LeanDojo-v2 Hsiang 2026` | 核验了 Magenta 09-10、Proof-R1 09-29、Lean Feedback 10-15、SemantEq 10-23、LeanDojo-v2 11-06、daVinci 11-12。arXiv 元数据为日期、版本、署名基准。 |
| 执行与证书 | `zkLLM ACM CCS 2024`、`site:usenix.org zkGPT USENIX 2025`、`site:eprint.iacr.org DeepProve 2026`、`site:anthropic.com provable inference FlashProve after:2026-09-09`、`"MetaPCR-LLM" proof-carrying reasoning` | 用官方 ePrint 合并多版本，报告承诺对象、形式假设和验证成本。FlashProve 技术报告与伴随博客作一项，DeepProve ePrint 与 CCS 出版合并一项。 |
| 向后追引 | Nexus v2 §2 与 Bibliography [29]、[64]、[68] → AlphaProof、Hilbert、LeanDojo；SemantEq v1 §3 及 Appendix A → ProofNetVerif、PutnamBench；由 FlashProve §5 追查 sumcheck、hash commitments | 对跨域方法只记录已核验的关系，比较与直接引用用不同类型。 |
| 向前追引 | 查询 `"LeanDojo" "LeanDojo-v2" 2026` 并定位 v2 §1/Refs；`"AlphaProof" "AlphaProof Nexus" Tsoukalas` 核实其把前作证明器接入新架构；`"zkLLM" "DeepProve" CCS 2026` 核实后作比较对象 | 先由前作名寻后作，再要求后作原文证明引用/继承。确认为三条方法更新；没有用引用次数排序。 |
| 作者轨迹与推荐 | Tsoukalas 的 PutnamBench → AlphaProof Nexus；Anandkumar 的 LeanDojo → LeanDojo-v2；Meta 研究页的 Related Publications 由 AutoformBot → AutoformBench；arXiv HTML 参考文献和原作工件入口 | 将论文、配套仓库、独立评论与同一研究的新版本分开；Nature Computational Science 11-19 评述只作 Nexus 辅助来源。 |
| 产业域检索 | `site:openai.com/index mathematical discovery Lean proof audit`；`site:anthropic.com/research reasoning formal math provable inference`；`site:deepmind.google AlphaProof formal verification`；`site:microsoft.com/en-us/research Lean formal specifications proof benchmark`；`site:ai.meta.com AutoformBench Lean theorem` | 近期窗口筛查 OpenAI 研究共享、Anthropic FlashProve、DeepMind AlphaProof Code、Microsoft VerifyThisBench 与 Meta AutoformBench。与主问题间接相关但有工件的官方来源进入综述。 |
| 附加产业域检索 | `site:machinelearning.apple.com/research mathematical reasoning verification theorem`；`site:research.nvidia.com theorem proving Lean reasoning verification`；`site:research.ibm.com neuro symbolic arithmetic reasoning transformer exact circuits`；`site:allenai.org Olmicro OMEGA reasoning` | 新近窗口有 Ai2 Olmicro 11-30。Apple、NVIDIA、IBM 的直接候选主要位于更早窗口；限域检索不能排除遗漏。Apple Hilbert、NVIDIA Nemotron/LeanDojo、IBM 电路和 ARLC 的原作已纳入。 |

## 筛除与更名

- 不采信热度、模型大小或机构作为证据等级。博客中的跨越型数学声明缺少可逐项审核的材料时，作为后续核验线索即可。独立媒体与汇编仅发现候选；在正式库中用原作者/出版方材料。
- arXiv 初稿、同文正式版和产业公告按唯一条目标识管理。VerifyThisBench 的初稿题目及顺序与 NeurIPS 2026 索引有差异，记录采用发表版名称、附 preprint 标识和最新 arXiv 版本信息。Nexus 以已验证 arXiv v2 记录；独立评述未纳入同 ID 的作者表。
- 个别 2026 条目的网页返回的日期与抓取时间、arXiv 版号或宣传站日期出现不一致（如 Meta AutoformBench），记录保留可核实的官方发布日期并说明选择。开放原文以持久链接索引，无原文镜像。
- 识别 IBM exact circuit 例后补充了 Apple Hilbert，并将外部 search 与手工指定参数的构造作为语义认证研究的互补对照。
