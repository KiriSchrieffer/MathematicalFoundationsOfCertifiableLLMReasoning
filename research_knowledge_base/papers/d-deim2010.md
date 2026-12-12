# d-deim2010 · Nonlinear Model Reduction via Discrete Empirical Interpolation

对照 [SIAM 原刊](https://epubs.siam.org/doi/10.1137/090766498) 与 [作者公开的 Rice TR09-05 原文](https://laertes.caam.rice.edu/tech_reports/2009/TR09-05.pdf#page=1)。以下证明定位为报告 §3 Lemma 3.2，并由 [Rice 公开学位论文](https://www.cmor-faculty.rice.edu/~sc3/files/thesis.pdf#page=1) Lemma 2.2.2 交叉核验。算例未独立复跑。

**问题与假设。** 在线演化只维护少量 POD 坐标时，直接计算整体非线性 \(f\in\mathbb R^n\) 仍可能需要 \(n\) 维工作。取有正交列的非线性样本基 \(U\in\mathbb R^{n\times m}\) 和不同坐标对应的选择矩阵 \(P\)。假设 \(P^\top U\) 可逆。若希望在线成本随 \(m\) 而非 \(n\) 变化，选中坐标的 \(f\) 必须能在相应的低成本下计算。

**原文证明。** 用 \(P^\top Uc=P^\top f\) 确定系数，由此定义 \(\mathcal D=U(P^\top U)^{-1}P^\top\)。原刊 §3 误差引理给出
\[
\|f-\mathcal Df\|_2\le \|(P^\top U)^{-1}\|_2\,\|(I-UU^\top)f\|_2.
\]
关键是 \(\mathcal D\) 为斜投影，并在 \(\operatorname{range}(U)\) 上恒等。将误差写成 \((I-\mathcal D)(I-UU^\top)f\)，斜投影的范数由插值子矩阵的逆控制。贪心选择坐标时，用已选插值空间无法解释的最大模残量位置加点。

**实验。** 原刊数值段比较对非线性偏微分方程离散系统的 POD 和 POD–DEIM；关注精度以及全非线性求值成本。性能是对所用算例的观察。

**保证范围。** 这是给定向量和基的局部近似界。要保证轨迹，需要对每步的基外残量有上界，再用稳定性常数传播。逆范数可很大，且有限训练样本的谱尾不能直接上界域外残量。

**作者假设与项目分析。** 假设降阶基覆盖相关非线性状态，由残量大小衡量覆盖。全局 softmax 的归一化分母涉及全部 key，很难直接按坐标低成本求值。应先尝试小模型中逐位置 MLP、门函数或受限 logits 子算子。残量核算方式可与 [@d-prudhomme2002] 比较，后者以可计算的稳定性估计换取输出保证。

**开放问题与项目设想。** 用固定长度训练状态构造 \(U,P\)，再对一组独立小格点枚举 \(\|(I-UU^\top)f(h)\|_2\)，比较 \(m\)、逆范数和端到端 margin。若数值开销或最坏残量没有下降，保留全阶或改用可界定的非线性。
