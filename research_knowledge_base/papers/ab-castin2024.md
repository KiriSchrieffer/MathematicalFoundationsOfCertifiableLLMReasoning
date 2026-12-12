# How Smooth Is Attention?

文献 ID `ab-castin2024` · [书目来源](https://arxiv.org/abs/2312.14820)

[ICML 2024 / PMLR](https://proceedings.mlr.press/v235/castin24a.html) · [arXiv v2 全文](https://arxiv.org/html/2312.14820v2)

## 数学对象与域

令 $X=(x_1,\ldots,x_n)\in B_R^n$，$B_R$ 为欧氏范数半径 $R$ 的闭球。§2 把一头注意力写为 $f_i(X)=\sum_j p_{ij}(X)Vx_j$，条目 $p_{ij}$ 为双线性 score 逐行 softmax，$A=K^\top Q/\sqrt{k}$。§§3–4 分 unmasked、causal masked 与相关度量；在普通欧氏乘积度量下对有限序列比较，在 mean-field 中对 token 的经验分布使用二阶 Wasserstein 距离。两者需要作者 Lemma 3.2 的桥接，不能随意交换范数。

## 原文定理与证明思路

- §3 Theorem 3.3：在 $B_R^n$ 上 unmasked 的 Lipschitz 常数最多为 $\sqrt3\lVert V\rVert_2(\lVert A\rVert_2^2R^4(4n+1)+n)^{1/2}$。Appendix C.3 计算 Jacobian，将直接 value 影响与通过 softmax 权重的变化合并，利用归一化与有界 token 控制各项。Proposition 3.4 用特选配置证明在适当谱与序列长度区间内 $\sqrt n$ 增长不能普遍改善。
- Theorem 3.5 的 mean-field $W_2$ 上界为 $\lVert V\rVert_2(1+3\lVert A\rVert_2R^2)e^{2\lVert A\rVert_2R^2}$，对固定 $R$ 与参数可独立于 $n$，但对域半径更敏感；§3 Eq. (1) 导出有限序列相应的 Jacobian 界。在另一大半径区间 Theorem 3.7 采用附加的配置条件。
- §4 Theorem 4.3、Appendix D.1 给 causal mask 紧域上界，公式的 $4n+1$ 换为 $n+1$。处理不同 mask 必须核查是否满足结论直接使用的结构。

## 原文实验

§5 用预训练 BERT／GPT-2、随机初始化与人工输入分析经验敏感性。作者报告真实数据约 $n^{1/4}$ 的增长，而挑选的对抗性配置接近 $\sqrt n$。经验趋势没有替代紧域上界；本轮未重新运行。

## 作者开放方向

§6 讨论更贴近实践的数据相关 regularity 及调节过大的 Lipschitz 常数的影响。在深层网络中得到有用的组合界仍是接下来问题。

## 本项目分析

[Kim et al.](https://arxiv.org/abs/2006.04710) 的无界域反例与此处的紧域界兼容。Theorem 3.5 明确借助 [Geshkovski et al.](https://arxiv.org/abs/2305.05465) 的估算。该论文约束注意力数值偏差；对真实完整模型，还需覆盖多头拼接、输出投影、残差、LayerNorm、MLP、误差范数和执行精度。哪怕逐层 bounds 全部成立，也要通过 decoder margin 和独立规格才能得到输出语义性质。

## 项目假设及实验

给定近似层 $\widetilde F_\ell$ 和共同覆盖可达态的域，先由残差给出 $\delta_\ell$，再用 $e_{\ell+1}\le L_\ell e_\ell+\delta_\ell$ 对误差归纳。对同一冻结模型比较整球与多局部域的证书成功率和运算成本；输出间隔小于误差上界时记录未知。用较大的序列或出域输入作负控，检验域覆盖与常数选择。
