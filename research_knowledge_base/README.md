# Mathematical Foundations of Certifiable LLM Reasoning

Phase 1 研究知识库。主问题是在明确的输入域、数值语义和任务规格下，能否从模型内部的连续计算建立可独立核验的离散推理正确性。Transformer 的可表达性、机制解释、模型输出一致性和对任务规格的正确性分别记录。

## 阅读与检索

- [分领域主题导航](topics/index.md)梳理定义、主要定理和知识依赖。
- [学术综述](reviews/academic-phase1.md)和[业界前沿综述](reviews/industry-frontier.md)按证书对象比较研究。
- [研究空白与实验](research_gaps/phase1.md)给出可证伪的假设、已有最接近工作和退出条件。
- [可认证算法结构涌现的原创性核查](research_gaps/certifiable-emergence-2026-12-12.md)对照训练动力学、全域验证和机制认证的已有结果，给出证书对等价表示敏感的反例。
- [核心阅读路线](roadmaps/core-reading.md)按数学依赖安排精读。
- [原始来源索引](sources/index.md)链接每条主源和已完成的独立笔记。[完整元数据](database/papers.jsonl)、[关系索引](database/relations.jsonl)和 [BibTeX](bibliography/library.bib)共用稳定文献 ID。
- [审计](logs/final-audit.md)记录计数、测试和核验边界。[进度](logs/progress.md)与各方向 discovery 日志提供恢复入口。

正文的 `[@文献ID]` 指向结构化目录同名条目。读论文时优先使用冻结版本和原文位置。索引保留论文、作者稿、官方项目说明的链接，不在项目中复制出版物 PDF。

## 本地检查与增量更新

在知识库根目录用 Python 3.10 或以上运行以下命令。无第三方依赖。

```powershell
python -B scripts/kb.py build --phase1
python -B scripts/kb.py verify --phase1
python -B -m unittest discover -s scripts -v
python -B scripts/refresh.py archive --as-of 2026-12-09
python -B scripts/refresh.py discover --since 2026-12-09 --through YYYY-MM-DD --query 'ti:transformer AND (abs:verification OR abs:certification)'
```

`YYYY-MM-DD` 替换为更新截止日。`--since` 为排他的 UTC 日期，每个主题使用上次完整覆盖的窗口，`--through` 为包含的截止日。脚本通过 arXiv Atom API 检索新提交并按当前目录里的 arXiv 标识单独检查新版本。`--max-pages` 可提高每组扫描深度，若结果被截断或版本接口漏掉 ID，先补扫再推进对应检索窗口。用 `--atom /path/to/feed.xml` 可对已保存的 Atom 结果离线重跑。其他来源按照主题原有检索策略手动复查并记录。

报告位于 `logs/updates/`，列出新增、已有项修订、待排重或待核验。人工检查主源及差异，保存旧目录快照，才把获批条目写入分区。版本修订沿用原 ID，记录当时来源与范围，复核受影响边、主题、研究问题和综述。内容不变的报告与快照可幂等重跑。CLI 不改动人工笔记、分区元数据及项目目标。

文献查询示例。浏览全部文件时使用 `rg`，需要结构化过滤时使用标准 JSON 解析。

```powershell
rg '"reading": "deep"' database/papers.jsonl
rg 'ce-somani2026' database/relations.jsonl
```

数据模型、关系语义和人工核验步骤见 [维护规范](AGENTS.md)。
