# Phase 3E.2 公开版校验

公开版将 15 份日志和 2 份 JSON 失败记录中 Windows 路径里的用户名统一替换为 `REDACTED`，共 48 处。异常类型、报错行号、实验数值及换行符均保留。原始记录留在本机。

[逐文件差异表](phase3e2-redactions.csv)列出每份记录的相对路径、替换次数、原始与公开字节数、两版 SHA-256。路径以 [Phase 3E.2 目录](../experiments/fp_certification/phase3e2/) 为起点。

从仓库根目录运行以下命令核验 GitHub 上的副本。需要 Python 3.12 和完整的 Phase 3E.2 目录。

```powershell
python -B -m publication.verify_phase3e2
```

验证程序先核对[冻结清单](../experiments/fp_certification/phase3e2/INVENTORY.json)本身的 SHA-256，再检查其中 46,829 份文件。17 份记录使用差异表中的公开版长度和摘要，其余 46,812 份仍使用原始清单。缺失、多出或不匹配的文件都会导致验证失败。

原始清单保持冻结，供后续阶段引用。在公开副本上直接运行原来的 `experiments.fp_certification.phase3e2.analysis.release` 会报告上述 17 项差异。本机原件仍适用原始命令。两种核验都只检查文件完整性，不会重新训练模型或重做实验。
