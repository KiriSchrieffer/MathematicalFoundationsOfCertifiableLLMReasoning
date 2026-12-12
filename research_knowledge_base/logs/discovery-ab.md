# A/B 文献检索记录

检索日 2026-12-09（项目日期）。A/B 包含 Transformer 表达性、注意力稳定性、动力系统、不变量、内部算法与因果机制。保留公开的原文索引；未复制 PDF 或绕过访问限制。

| 方法及来源 | 检索词或种子 | 范围与核验 |
| --- | --- | --- |
| 基础与理论障碍；arXiv、ACL Anthology、JMLR | theoretical limitations self-attention；hard attention circuit complexity；Attention is Turing-Complete；log-precision；logarithmic depth | 2017–2026。直接查论文摘要、版本历史和发表页；对若干核心结论读取正文 |
| 数值分析；arXiv、PMLR、AMS | Lipschitz self-attention；How Smooth Is Attention；pure attention loses rank；self-attention particle dynamics；gauge symmetries | 2017–2026。用论文标题页、Theorem 3.3/3.5/4.3 与原始出版索引核验 |
| 机制与算术；arXiv、ICLR / OpenReview、NeurIPS、ACL | Fourier grokking modular addition Nanda；clock pizza；group operations circuit；automated circuit discovery；word problem mechanistic fragility | 2021–2026。核验作者图表与公开代码链接；对摘要级文献保持适当阅读状态 |
| 前沿（最近三年、十二个月、九十天）；arXiv、ACL、PMLR | 2026 September October November mechanistic interpretability learned arithmetic；transformer length generalization 2026 C-RASP；Certified Mechanistic Interpretability；four-stage decomposition；dissociated arithmetic circuits | 分别用 2023-12-09、2025-12-09、2026-09-10 为下界，记录到 2026-12-09。90 日例为 ab-qu2026、ab-kisako2026、ab-lopes2026；论文索引月不能作为提交时间 |
| 向后引文；主文、参考文献 | Merrill & Sabharwal §1 → Hahn、Hao、Merrill 等；Tracr §3 → RASP；Castin §3.5 → Geshkovski | 原文的引文位点与条目联合核验；见关系文件 |
| 向前引文；关键词和种子结合后回查正文 | Nanda → Zhong NeurIPS §2；Wang IOI → Zhang §4.4；Yang 2026 → Zetzsche §1、§2.5 | 后续文献显式指向种子，核对引用和真正承接的断言 |
| 作者轨迹；[David Chiang 研究页](https://academicweb.nd.edu/~dchiang/publications.html)、arXiv、COLM/PMLR | Yang / Chiang 从 counting logic 到长度复杂度和压缩见证；Merrill / Sabharwal 从 log-precision 到 logic、CoT 和 log-depth | 以作者加关键词寻找同系列，也查合作者论文，涉及范围和证据按主文单独记录 |
| 相关文献及跨领域跟踪；[Strobl 等综述](https://aclanthology.org/2024.tacl-1.30/)、[Zetzsche 原文](https://arxiv.org/html/2609.08851v1) | 表达力模型表；temporal logic → counter automata → integer VASS → power words；群表示 → 模加与有限群角色 | 以综述和正文 related work 为引导，入库依据是来源直达或原论文。暂未入库的相关候选包括深度层级 Knee-Deep in C-RASP、AI 电路解释器与排序机制文章 |
| 疑难条目和来源去重；出版页与 arXiv Submission history | 1901.03429/20-302、2609.26112、2609.08851 | Pérez 2019 预印本范围还含 Neural GPU，库中仅收 JMLR 的 Transformer 工作；2609.26112 的 v1 页面日期为 2026-08-17，与其 ID 月份不同；2609.08851 的 arXiv v1 为 2026-09-08，会议状态保守记预印本 |

最深阅读涉及 ab-nanda2023、ab-merrill2023、ab-yang2026、ab-zhang2026 与 ab-castin2024。阶段范围采取按问题与证据分层的系统性初始样本，未声称获得搜索库的全体命中。用 Python urllib 直接请求 arXiv 超时，原文核验由授权联网工具完成。预印本的定理、作者实验、项目推导分别保存；本轮未运行论文作者的训练或数值仿真。
