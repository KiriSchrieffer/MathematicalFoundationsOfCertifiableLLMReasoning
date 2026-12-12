# AlphaProof Nexus

- ID `fg-nexus`
- [arXiv v2 全文](https://arxiv.org/html/2605.22763v2)、[作者发布的 Lean 结果](https://github.com/google-deepmind/alphaproof-nexus-results) 和 [Nature Computational Science 独立 Research Highlight](https://www.nature.com/articles/s43588-026-01103-9)。
- 2026-12-09 阅读 v2 §§2–6 和补充架构，全文按可核实的 arXiv v2 版本引用。未重新编译结果仓库。

## 问题、模型与假设

输入包括固定 Lean 定理、其依赖和带授权编辑范围的 sketch，可以留下未解决的目标；部分参数也可声明为待搜索对象。§2 的 basic agent 以多个各自独立的 episodes 生成草稿并请求 Lean 反馈，保留带经验记录的草稿继续求解。Fig. 2 与补充 Fig. 5 的完整 agent 增加 AlphaProof 补子目标与 population database 的进化选择。其过滤条件包括固定定理规格、代码可检查、无未解目标、无未授权公理。形式化地用
\[
\operatorname{Accept}_{\mathcal E}(p,\varphi)\ \Longrightarrow\
\mathcal{E}\vdash \varphi
\]
表示验收范围，其中 \(\mathcal E\) 为锁定版本的逻辑环境和公理政策。这个式子是本笔记对可信边界的表述。

## 原文可查证明与结果示例

§4 Optimization Theory 以选定学习调度的 Anchored Gradient Descent-Ascent 为例，作者报告凸凹优化的精确 \(\mathcal O(1/t)\) 收敛率，较界限更慢的既有分析改进。草稿允许指定的调度参数变化，最终数学结论绑定产生的参数，而非对所有调度成立。源文叙述证明使用离散论证，基于所选参数建立/推进与 anchored 更新匹配的势量控制。证明工件和准确前提应以 [结果仓库](https://github.com/google-deepmind/alphaproof-nexus-results) 中相应形式题为准。§4 Graph Theory 的 bipartite reconstruction 只在额外类型条件下得到证明，无限制形式保留为开放问题。

## 原文实验

§3 Table 1 和摘要报告在固定收集的 353 道 Erdős 开放问题中解决 9 道（表含部分变体），并在另一组选取的 492 个 OEIS 猜想中证明 44 个。§5 Fig. 3 的比较在六道问题图示多个设置的成功率和费用，简单循环可以复现所有九道解出题，但某些困难题的成本劣于完整 agent。费用按实验定义计量，找出可解题目的一次整体搜索成本不可由成功题费用估算。抽样、访问专有模型和随机性影响复现。

## 作者解释与边界

作者在 §6 将形式验证视作筛选值得审查的候选证明的机制。固定 formalization、允许编辑位置、依赖与可信 checker 是适用条件。定理选择覆盖和模型生成逻辑不能从已有证明的可验收性推出。模型选择适用的草稿状态和策略由系统实验展开，目前未见源文给出对生成器任意内部状态的正确性证明。

## 本项目分析与待验证方向

Nexus 的搜索—反馈对照很适合提供外部 proof-search 基线。若希望研究 neural simulation，可固定相同的一步 proof-state 任务，比较一个带已验证解码映射的内部策略和 Nexus 式生成器在合法性、拒绝率、平均搜索成本的表现。由 [AlphaProof 原文](https://www.nature.com/articles/s41586-025-09833-y) 追踪专用证明器，由 [SemantEq](fg-semanteq.md) 跟踪规格等价验证。先于对比固定陈述、库版本与公理清单。内部抽象证书是否降低每轮校验成本是待检验假设。
