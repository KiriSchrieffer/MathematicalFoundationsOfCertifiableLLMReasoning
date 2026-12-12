# D · 可认证近似与降阶建模

## 数学依赖

1. **低秩矩阵近似**。Eckart–Young 给固定矩阵的最优 Frobenius 截断，Halko 等引入近似值域、后验随机探针与高概率范数界。Frequent Directions 给独立的确定性协方差 sketch。三类范数、矩阵访问权限和数据覆盖范围均要注明。[@d-eckart1936] [@d-halko2009] [@d-ghashami2015]
2. **POD、reduced basis、DEIM**。快照拟合说明基在数据矩阵上的投影误差，把近似放到动力学中还须计算状态与非线性残差。DEIM 的基外误差乘插值条件数。PDE 的后验输出界使用误差–残差方程、稳定性下界和可离在线分离的结构。稳定性常数不能从流体、PDE 无条件搬到 Transformer。[@d-rathinam2003] [@d-binev2011] [@d-deim2010] [@d-deim2012] [@d-prudhomme2002] [@d-grepl2005]
3. **离散层和非线性潜空间**。Transformer 层序列有独立的离散传播规则，按离散残差选取 Petrov–Galerkin 补充对照。若低阶线性空间近似不足，可使用非线性流形，但需独立验证编码与解码稳定性。[@d-carlberg2015] [@d-lee2018] [@d-uy2021]
4. **Attention 近似与复杂度**。随机特征、landmark 和序列投影近似不同算子。多项式近似依赖幅值并受 SETH 条件下界约束。FlashAttention 是系统时间/内存对照，其 IO 模型与算术复杂度分开。[@d-performer2020] [@d-nystrom2021] [@d-linformer2020] [@d-alman2023] [@d-keles2022] [@d-hyperattention2023] [@d-flash2022]
5. **校准与验证成本**。任务分布下的有效 LoRA rank、压缩校准误差、对固定矩阵的后验验证查询对应不同保证。验证探针的复用有独立与嵌套条件。[@d-conangla2026] [@d-svdllm2024] [@d-svdllm2025] [@d-liu2026]

## 从数值界到正确性

| 证据 | 典型形式 | 还需要什么 |
| --- | --- | --- |
| 近似误差 | \(\|h_\ell-\hat h_\ell\|\le e_\ell\) 或 \(\Pr(\|M\|\le b)\ge1-\delta\) | 已验证的域与误差传播。概率界需给随机对象、独立性和联合失败预算。 |
| 输出一致性 | \(\hat z\) 的最小 margin 大于两倍 logit 误差上界 | 固定候选集与 tie-breaking。自回归还需对生成路径逐步应用或用不变量。 |
| 输出语义 | \(S(x,y)\) | 验证参考读出对应形式规范，给定输入域，证明规范有效。 |
| 内部算法 | 一个覆盖可达状态的 commuting or simulation condition | 为每个离散变量提供可靠读出、转移规格及干预或符号证据。 |

优先用小模型跑这一顺序。全阶验证作基线，残差认证与潜空间形式证明分别计费，在证书中报告分母（全输入域）和可接受子域。跨主题见 [学术综述](../reviews/academic-phase1.md)。
