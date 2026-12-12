# SemantEq

- ID `fg-semanteq`
- 来源为 [arXiv v1 全文](https://arxiv.org/html/2610.32919v1) 与 [作者代码和评估数据](https://github.com/hlxr89/SemantEq)。
- 2026-12-09 核查了 §§2–5 和附录 C、F–H 的相关部分。预印本，未运行 Lean 工件。

## 问题、假设与模型

给定同一形式库 \(\mathcal L\) 的两个命题 \(P,Q\)，怎样判断它们以可审计的方式表达同一个数学问题？仅检查 \(P\to Q\) 与 \(Q\to P\) 会把独立已知成立但内容不相干的命题判为等价。§2.1 Definition 2 以两个方向的受限变换链定义关系。允许的步骤包括 rearrangement、change of variables、weakening 和受上下文及极性约束的 library bridge。记单向合法链为 \(\rightsquigarrow_{\mathcal L}^{*}\)，则可重写定义为
\[
\operatorname{SemantEq}_{\mathcal L}(P,Q)
\quad\Longleftrightarrow\quad
P\rightsquigarrow_{\mathcal L}^{*} Q\ \land\
Q\rightsquigarrow_{\mathcal L}^{*} P.
\]
作者把数学库中等式或双蕴含结论视作有意义重写的近似。库和允许的桥是关系的参数。

## 原文证明

§2.1 Proposition 1 与 Appendix C.2 证明 \(\operatorname{SemantEq}_{\mathcal L}\) 是等价关系，且蕴含 \(\mathcal L\vdash P\leftrightarrow Q\)。每一步用逻辑或桥实例建立方向上的蕴含，再组合证明项。空链给自反，交换两条链给对称，顺接链给传递。

Proposition 2（Strictly finer）说明，在忽略 bridge 并将非逻辑符号视为不透明时，受限变换不等同于通常逻辑等价。其反例以 \(\forall x{:}\mathbb N,\ 0\le x\) 及与 \(\forall x{:}\mathbb N,\ x=x\) 的合取比较。C.2 Lemma 1 约束链能使用的事实，证明通过构造保持首命题却使新增合取失败的解释。论文明确将此严格性断言限定到无桥链。

## 原文实验

§2.2 Fig. 2 的 SemantEq-Eval 先过 relevance gate，沿两个方向尝试重写和检索，再检查证明。§4.1 Fig. 4 的 ProofAudit 检查已生成的证明项，按目标推导、给前件的实参、重写理由三种位置约束常量和使用方式，并在一定条件下重放缺少前件的证明。

§3.1 Table 1 按作者重审标注，接受 242 项且无假阳性，召回率 65.6%。使用原发布标注召回率为 51.4%，两种口径应分别报告。§4.2 Table 3 的单独 certification set 中，最佳提示接受 330/407 个等价对、0/104 个非等价对，这是有限数据结果。

## 作者假设与局限

作者假设典型数学库的 bridge 反映数学共同体认可的同一内容。任意求证前提的能力可使不当桥变得可用，§5 明确指出数学库并非理想桥集。实现的不可接受结果混合了无合适桥、搜索预算不足、audit 过严等原因。Appendix F/G 讨论实现调整与 replayer 的限制。该关系操作于两个已形式化命题，原始自然语言和参考公理化的意图仍需独立审计。

## 本项目分析与待验证方向

可把 \(\alpha(h)\) 与参考规格的等价审计放在 Transformer 的 simulation proof 之后。另需定量证据说明 \(\alpha\) 稳定及其 concrete-to-abstract 交接正确。与 [ProofNet](https://arxiv.org/abs/2302.12433) 的任务思想以及 [ProofNetVerif](https://aclanthology.org/2025.emnlp-main.907/) 的重审评估配套使用。对高度对称的算术题，可构建两类 adversarial-equivalence 负例，一类删真实前提，另一类用已知真命题替换语义；检验受限变换能否拒绝二者，此处为项目假设。
