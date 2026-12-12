# Progress measures for grokking via mechanistic interpretability

文献 ID `ab-nanda2023` · [书目来源](https://arxiv.org/abs/2301.05217)

[arXiv v2 原文](https://arxiv.org/pdf/2301.05217v2) · [作者提供的图表和复现材料](https://www.neelnanda.io/grokking-paper)

## 规格与模型

给定 $a,b\in\mathbb Z/P\mathbb Z$，规格为返回唯一的 $c=(a+b)\bmod P$。§3 的主实验取素数 $P=113$，输入为 $a,b,=$ 三个 token，读第三位置输出；模型为一层 ReLU Transformer，128 维 embedding、4 heads、512 个 MLP hidden units、独立 unembedding、无 LayerNorm。用约 30% 的 $113^2$ 个有序数对训练，剩余用于测试，采用 full-batch AdamW（学习率 $10^{-3}$、weight decay 1，40,000 epochs）。§3 的假设与设定属于合成实验域。

## 原文数学论证

§3.1 的 Fourier multiplication algorithm 使用 $w_k=2\pi k/P$。先对输入构造 $(\cos w_ka,\sin w_ka)$ 和 $(\cos w_kb,\sin w_kb)$，通过角和公式计算 $\cos(w_k(a+b))$ 和 $\sin(w_k(a+b))$。和每个输出候选 $c$ 的相应 cosine / sine 配对，产生 $z_c=\sum_{k\in K}\alpha_k\cos(w_k(a+b-c))$。在 $\alpha_k>0$，且至少有一个频率与 $P$ 互素时，理想 $z_c$ 仅在 $a+b-c\equiv 0\pmod P$ 时达到最大值。该结论针对理想化算法；原文没有建立对任意训练权重的精确函数等式。

## 原文实验结果

§4.1 找到 embedding、activation、unembedding 的强周期结构；§§4.2–4.3 用低维傅里叶和三角多项式拟合分析其运算及最终 logits。§4.3 将 113×113×113 个 logits 近似为五个目标方向时，报告 test loss 从约 $2.4\times10^{-7}$ 降至 $4.7\times10^{-8}$。§4.4 的针对性消融移除任一关键频率使 loss 明显增加，删除非关键频率则在主实例改善 loss。§5、Fig. 7 用 restricted loss（保留关键频率）与 excluded loss（删除关键频率）识别记忆、回路形成、清理三个阶段。Appendix C.2 报告额外架构、模数和数据划分的验证；复现材料可用，本轮未运行。上述权重、拟合和干预是针对相应模型和有限域的实证记录。

## 作者提出的待验证设想

§6 希望研究类似的连续进展度量能否解释更一般模型的突然行为变化。对其他任务或规模的适用性无定理。

## 本项目分析

可核证对象分为最终模加正确和中间状态是否遵循 Fourier 步骤。前者可用数值残差加规格间隔，后者还需逐层抽象映射和转移一致性。相比 [Clock / Pizza](https://arxiv.org/abs/2306.17844) 的出版物（数据库 ID ab-zhong2023），同一规格可能有多个内部轨迹。Chughtai et al.（ab-chughtai2023）把研究对象扩展到角色函数与非交换群；这提供了更强的外部规格和对照设计。

## 项目假设及证伪实验

取固定域 $D$，以严格区间算术给出统一界 $\lVert\hat z-z\rVert_\infty\le\epsilon$，其中 $z$ 是理想算法 logits，$\hat z$ 是被冻结模型的 logits。若理想正确类最小 margin $m>2\epsilon$，则有限域 argmax 一致。先在 $P=113$ 枚举所有输入校验此充分条件与逐对预测，随后改变架构、种子和随机噪声评估界的紧度。对不同 checkpoint 可能出现 $m\le 2\epsilon$，应记录未知而保留独立的枚举结果。若要证实算法行为，包括候选状态、转移和可达域在内的关系必须能从真实权重重建；识别若干强频率无法单独判定此问题。
