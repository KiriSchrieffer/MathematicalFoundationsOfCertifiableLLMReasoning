# FlashProve

- ID `fg-flashprove`
- [Anthropic 技术报告](https://www.anthropic.com/document/flashprove-technical-report)、[发布说明](https://www.anthropic.com/research/provable-inference) 与 [实现和 Lean 证明](https://github.com/anthropics/FlashProve)。
- 2026-12-09 查阅报告 §§1–7 和 Appendix 的相关部分。报告例程与 Rust/C++ 等实现的独立端到端验证并未在本项目运行。

## 问题、关系与假设

弱客户端持有模型权重承诺，想证明应答 token 与承诺模型的整数算术执行相符，同时隐藏权重与见证。以 \(C\) 表示承诺，\(x\) 和 \(y\) 为输入、输出，\(w\) 包含权重及计算轨迹，关系可概写为
\[
\exists w:\ \mathcal R(C,x,y;w)=1 .
\]
报告 §4 的 Lean 关系定义了可接受的具体推断流程。§§2–3 使用 random oracle model（ROM），BLAKE2 压缩函数为实现中的代入。§5 的 IOP 用 Reed–Solomon 编码、sumcheck、fold/hop 与查表等，将模型约束化为有限域上的编码见证。Merkle commitments 与 Fiat–Shamir 变换把互动压缩进简洁的非交互参数。

## 原文形式化结论与保证对象

§4 pp. 6–7 明示相对于 \(\mathcal R\) 的 completeness、computational soundness 与 zero knowledge，三者以 \(\varepsilon_1,\varepsilon_2,\varepsilon_3\) 误差界度量。§7 的范围进一步区分形式化到 IOP 的证明、到 ROM 的转换以及已实现的批处理。Lean 提供参考 verifier；论文没有 C++ 快速 verifier 实现与 Lean 规格的正式等价证明。使用具体哈希实例，以及采样、量化和硬件实现差异，需要各自的假设或检查。保证对象是执行关系里面的输出和承诺的匹配；零知识还主动隐藏中间计算。

## 原文实验

§6 p. 17 的测量以 4-bit Llama 4 Maverick、单 H100 和批量请求为设置。每个 1,024 token 请求的证明约 18.78 MB，约 110 token/s 按被处理的所有 token 计算，而 §6 同时区分被直接检查的 token。单请求约 58 秒、约 17.6 token/s。官方伴随说明报告对 vLLM 推断约 70–95 倍 GPU 时间，取决于负载和比较批次。客户端示例用 CPU 校验，官方说明中的舍入值和技术报告的具体数值口径分开。

## 作者讨论与实际边界

§7 与 Appendix 的 post-hoc 逻辑把证明生成和请求执行分开，可以用成功证明覆盖已上线输出的整段记录，但跨实现时浮点非确定性与量化差异需处理。作者把原型定位为大规模 MoE 可证执行的可行性展示。审计时应固定量化配置、被检查位置、参考 verifier、承诺及威胁模型。

## 本项目分析与待验证方向

为避免在不可信执行环境下混淆结论，proof-carrying execution 可作为额外的 Layer 1 证据；还要用 abstraction simulation 证明 Layer 2 的算法行为，再由任务规格和忠实形式化建立 Layer 3 的语义正确性。可把同一错误答案用错误求解的确定模型生成并正确证明执行，作为可证推断不蕴含任务正确性的负对照。参见 [zkLLM](https://arxiv.org/abs/2404.16109)、[DeepProve](https://eprint.iacr.org/2026/1112) 与 [SemantEq](../papers/fg-semanteq.md)。
