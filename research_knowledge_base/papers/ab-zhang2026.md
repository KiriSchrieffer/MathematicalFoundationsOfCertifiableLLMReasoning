# Certified Mechanistic Interpretability: Lifting Single-Input Findings to Bounded Neighbourhoods

文献 ID `ab-zhang2026` · [书目来源](https://arxiv.org/abs/2609.26112)

[arXiv v1 全文](https://arxiv.org/html/2609.26112v1) · [版本索引](https://arxiv.org/abs/2609.26112)

## 问题与适用域

预印本探索如何把输入点上的注意力观察扩展至连续输入扰动域。§2 Eq. (1) 建立以 $x_0$ 为中心的 embedding-space 盒 $x=x_0+\epsilon\alpha$（$\alpha\in[-1,1]^{Sd}$，$S$ 为长度、$d$ 为嵌入维度）；文中也考虑可用 constrained polynomial zonotope（CPZ）表示的更结构化扰动。保留共同生成元和依赖项，用 simplex 约束 $\sum_j s_j=1$。Q1 是注意力 top-$k$，Q2 是证据 token 集合的注意力总质量，Q3 是注意力分布的熵；对象是选定 head 与位置上的内部量。

## 原文数学论证及其条件

- §3.1 Theorem 1、Lemma 1、Appendix A.3：牵涉同一 query 的比较可直接用 score 差 $\Delta_j=a_j-a_{j^*}$，因为同一行 softmax 的排序与 score 一致。无提前 LayerNorm 时，仿射 $Q,K$ 的乘积为 $\alpha$ 的二次项。对 $p=c+v^\top\alpha+\alpha^\top H\alpha$，$H$ 对称时有 $\sup p\le c+\lVert v\rVert_1+\sum_k\max(0,H_{kk})+2\sum_{k<l}|H_{kl}|$。若对所有竞争者 $\overline\Delta_j<0$，则 $j^*$ 在整域唯一第一。pre-LN 情形另依赖可靠的独立生成元包络。
- §3.2 Proposition 2：若 softmax 权重的逐坐标上下界是 sound 的，则可求 simplex 与盒的交集中证据总质量下界。§3.3 Proposition 3 用坐标界和 simplex 处理熵。下游优化正确与否还取决于输入的包络是否覆盖真实可达态。
- §§4.2–4.3 文章区分解析 spectral Lipschitz fallback 与实际运行使用的 sampled remainder。后者用采样与固定安全系数校准。解析的有界余项可让 Jacobian-zonotope 推导成为条件性充分条件；采样估计不自动提供点态均匀上界。

## 原文实验结果

§4.4 Table 1 用 60 个 IOI prompts 测 duplicate-token head。在 $\epsilon=5\times10^{-4}$ 时报告 head 0.10 为 100%、0.1 为 1.7% 的 Q1 认证率；比较的是本文设置与基线，未独立运行。Table 2 汇报 BERT-tiny、GPT-2 的局部与输出稳定性；§4.3 明言多层及 end-to-end 数字依赖 sampled remainder。本库将相应实验归作校准证据，保留论文中单层解析构造的独立强度。

## 作者提出的待验证问题

§6 建议扩展到多个 head 组合的 circuit-level 认证，并列出深度、维度、单 seed、离散 token 和 counterfactual 分析的限制。

## 本项目分析

LayerNorm 的零均值恒等式和模长关系应分别核验。标准 $z=(x-\mu)/\sqrt{\operatorname{Var}(x)+\epsilon_{\rm LN}}$ 给 $\sum_k z_k^2=d\,\operatorname{Var}(x)/(\operatorname{Var}(x)+\epsilon_{\rm LN})\le d$，当 $\epsilon_{\rm LN}>0$ 时只能用该不等式。这足以由 Cauchy–Schwarz 推出 Appendix A.1 Theorem 4 的坐标上界，但 §4.1 写成带正 $\epsilon_{\rm LN}$ 的等式，不应作为可达集等式加入验证器。这里的推导是本库核验，未发现作者更正。Table 1 直接引用 [Wang et al.](https://arxiv.org/abs/2211.00593) 的 IOI head；稳定注意力排序和离散算法状态转移是不同的被证性质。本文可定位到的数学保证不延伸到自然语言输出语义。

## 项目假设及证伪实验

在短串、一层、确定性算术模型上优先实现解析 score-margin 检查和 exact enumeration 对照。然后以解析包络替代 sampled remainder，再加入小规模规范和独立 decoder。报告解析覆盖率、采样覆盖率和经验证的语义谓词；若只看到局部 attention 稳定也按对应性质归档。
