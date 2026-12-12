# A/B：Transformer 数学和内部算法

## A. 数值结构、表达性与复杂度

- **层算子和谱条件**。从 ab-vaswani2017 的多头缩放点积和残差结构出发。[Castin et al.](../papers/ab-castin2024.md) 在紧 token 域估计 attention Jacobian，ab-kim2021 给出无界域反例。ab-dong2021 的 rank-one 退化依赖纯注意力；ab-geshkovski2023 与 ab-geshkovski2025 则研究理想动力系统的聚类、谱条件及连续极限。低秩与聚类可产生候选压缩基，有限深度输出及语义需要逐步核验。
- **计算模型假设**。ab-perez2021 的理想通用性和 ab-hahn2020、ab-hao2022 的模型限制按算术和 attention 规则核对。比较 ab-merrill2022 的 saturated 架构、[log-precision 上界](../papers/ab-merrill2023.md) 和 ab-merrill-depth2025 的可增长深度。ab-yun2020 的连续逼近定理用于固定长度紧域存在性分析。ab-sanford2024 将深度与并行通信轮次挂钩；ab-merrill-cot2024、ab-feng2023 把解码步数纳入行为能力。
- **逻辑、长度与不变量**。ab-weiss2021 提供 RASP 算子，ab-yang2024 编译计数时序逻辑，ab-merrill-logic2023 给出含多数数量词的逻辑表示。[Yang et al.](../papers/ab-yang2026.md) 证明一般片段的不可计算长度界，ab-zetzsche2026 给出受限片段的压缩串界。ab-wang-gauge2026 的理论预示实验中应检验参数坐标下的不变量是否属于选定群作用。
- **关键核验变量**。输入长度与有效 token 界、掩码及 tie 规则、浮点或形式精度、深度是否固定、循环步数、参数是否均匀、解码器定义。对近似另记录误差范数、残差的可计算性和是否满足可达态覆盖。

## B. 程序发掘、机制验证与实验

- **正确算法与已知机制**。ab-lindner2023 的 Tracr 模型具有声明式程序，适合做候选机制准确定位正控。[Nanda et al.](../papers/ab-nanda2023.md) 用频域拟合和消融分析学得的模加，ab-zhong2023 显示相同任务存在不同机制，ab-chughtai2023 将实验扩展到一般有限群。ab-liu2023 的自动机捷径表明行为一致可以由不同并行过程产生。
- **电路干预与反例**。ab-wang2023 是真实 LLM 的局部工作范例；ab-conmy2023、ab-syed2023 用剪枝和线性化生成候选子图。[Zhang et al.](../papers/ab-zhang2026.md) 区分局部注意力稳定的解析充分条件和启发式采样下的深层数字。ab-qu2026 的应用题规划干扰、ab-kisako2026 的语言/计算电路对比和 ab-lopes2026 的分层结构都是近期对照，证据限于报告的实验。
- **从识别到证明**。给定网络状态 $x_\ell$ 和离散状态 $s_\ell$，先找 $\alpha_\ell(x_\ell)$ 并记录候选集合和不确定域。再在已覆盖可达域上证明 $\alpha_{\ell+1}(F_\ell(x))=\tau_\ell(\alpha_\ell(x))$，或证明对关系成立的 forward simulation 加上输出读出正确。测试已知编译程序、模加不同种子、反例自动机和语义保持干扰四组。证书失败只给出未知，需单独区分反例和保守边界。此段为项目研究方案。

