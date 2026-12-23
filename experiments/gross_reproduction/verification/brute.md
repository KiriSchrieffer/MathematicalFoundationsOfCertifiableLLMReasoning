# Max-of-4 全域核验

## 判定与穷举

[Gross 等 v14](https://arxiv.org/pdf/2406.11779v14) 附录 D，Thm. 1、Alg. 1 用均匀域中的正确计数定义全域准确率。附录 C 式 (4) 右式写成目标严格胜出。若目标与另一个最大项并列，左式的单值 argmax 需要另定语义。这里同时记录最小编号优先的 correct、所有最高分并列的 ties、目标并列的 target_ties 和严格胜出的 strict_correct。下界审计对目标并列一律不接受。

独立实现 [brute.py](brute.py) 与 [brute.cpp](brute.cpp) 仅用于无偏置、可学习绝对位置编码、单层单头、无归一化、无 MLP、无 EOS 的长度四任务。设 $R_{it}=E_t+P_i$、$q=x_3$，令

\[
s_{qit}=\langle R_{3q}Q,R_{it}K\rangle/\sqrt d,\quad
h_{qit}=\exp(s_{qit}-\max_{j,t'}s_{qjt'}),\quad
z_{qit}=h_{qit}(R_{it}VOU+R_{3q}U).
\]

固定 $q$ 时分数整体平移，实数下不会改变 softmax。末位 logits 等于 $\sum_i z_{qi x_i}/\sum_i h_{qi x_i}$。作者 [run_model_cached](../upstream/code/gbmi/exp_max_of_n/verification/brute_force.py) 给每个位置减去该位置取最大 token 的分数，抵消了 EQKP，通常会改变相对权重。[缩小词表的对照](../results/shift.json) 通过固定同一位置计算平移量来修复该问题。本实现先合并 embedding 与位置项，沿 $q$ 统一移位。FP64 对应本实现中的运算顺序。极端分数跨度超过 500、非有限数或分子量级异常直接拒绝，未用区间方法证明实数舍入界。

每个 $q$ 独立遍历 $a,b,c$ 的字典序笛卡尔积。共 $V^4$ 个输入。每次固定 $q,a,b$，预加前两项及末项，然后对每个 $c$ 加第三项。逐输出计算分子时，将目标项暂置负无穷以求最强竞争者。目标没有严格胜出时，再完整扫描包含目标的所有候选，记录最小编号胜者与最高分并列。margin 是有符号的目标减最强竞争者，按共同正分母还原为 logit 单位。近零统计 abs_margin_le_1e9neg 包含 $|margin|\le10^{-9}$。prediction_sha256 将每个 $q$ 的 $V^3$ 个预测按 uint8 编码取 SHA-256，再对按 $q$ 递增拼接的原始摘要取 SHA-256。

- bad_ids 是所有目标非严格胜出输入的编码，按 $aV^3+bV^2+cV+q$ 升序。须用此表与 Cubic 接受的具体 token 子集核对。
- bad[q,m,n] 是组内严格失败输入的最大 gap。$m$ 为全序列最大值，$n$ 为三个前缀位置中小于 $m$ 的个数。若 $n>0$，gap 是 $m$ 减小于 $m$ 的前缀 token 最大值。若 $n=0$ 且失败，记 $V$。全组无失败记 0。按最小 gap 单调接纳的规则可以直接比较此表。
- 枚举过程对每个组累加实际计数并与组合公式核对。$q\le m$ 且 $n<3$ 或 $q=m,n=3$ 时，组大小为 $\binom3n m^n$，含 $0^0=1$。其余组为空。每个具体序列唯一确定 $q,m,n$。

## 核验与成本

抽查的直接推理对每个输入单独算注意力，按行 softmax 后做值聚合、输出投影、残差与读出。$V\le8$ 时全检。其余每个 $q$ 用 PCG64 种子 123 的顺序流抽 16 个前缀，并加入全低、全高、全等、首个失败、首个目标并列、最小/最大/最接近零的 margin 及前 64 个近零项，去重。记录抽查数、输入编码哈希、反例与 FP32 敏感性。路径与直接 FP64 logits 的绝对差须不超过 $10^{-9}$，核验的 C++ margin 偏离及候选相对直接胜者损失均须不超过 $2\times10^{-9}$。微小的 argmax 分歧仍会记录。此抽查范围不能推及未抽序列的 FP32 计算。

wall_s 和 cpu_s 从建立 $h,z$ 到生成非严格失败列表和摘要，含分组 census、线程及归并开销。初次 g++ 编译与加载、输入检查、抽查索引预生成及文件写入未计时。audit_s 与 audit_cpu_s 另记直接对照。Windows peak_bytes 为该进程截至穷举结束的峰值工作集，包含之前的任何任务。默认最多 12 个工作线程，按查询处理，单线程同时保存 $V^3$ 项 margin、预测及并列标记，不保存全域 logits。另需 $O(V^3)$ 量级的四位置表与 $O(F)$ 失败列表，其中 $F$ 为非严格失败数。

flops_estimate 估计内核浮点加、减、除，均记一次。固定 $a,b,q$ 有 $2V+2$ 次预加，每次循环有 $V$ 个含哨兵的分子相加、一次目标相加、一次分母相加和 margin 的减、除。非严格失败另做 $V$ 次相加。合计 $V^3(2V+2)+V^4(V+4)+FV$。不含建表、比较、排序、索引和独立审计。不能用这个数直接换算论文的总计算步骤或解释维度。

## 运行方法

在实验目录内运行，需本地 Python、NumPy、psutil 和支持 C++17 的 g++。编译不启用 fast-math，关闭 FMA 收缩，按宿主能力使用 AVX2，编译器和源码指纹写入 stats.build。用下列命令核对合成小域的全部预测、反例表、分组、极低 margin 和位置扰动。

    .venv/Scripts/python.exe -m unittest discover -s tests -p test_brute.py -v

独立重训由 [scripts/train.py](../scripts/train.py) 实现，按 [MAX_OF_4_CONFIG](../upstream/code/gbmi/exp_max_of_n/train.py) 和附录 B.1。四个 seed 分别由配置 seed 派生 model 与 dataset_seed，再由 dataset_seed 派生 train 与 test。[作者散列](../upstream/code/gbmi/utils/hashing.py) 的四字节小端值来自版本字节 0 和紧凑 JSON 对应 MD5 的前三字节。按 CPU 的批量均匀采样，每个数据流将前 256 条与逐条生成核对，并保存完整输入张量哈希。

[TransformerLens 2.9.1](https://pypi.org/project/transformer-lens/2.9.1/) 公开 wheel 的 SHA-256 与作者 poetry.lock 的 d0d6cf9069e36e4dae01f39074a92b319773f72cd1016dd974ad744611c548d6 一致。静态核对 HookedTransformerConfig.py 的默认参数和 [HookedTransformer.init_weights](https://github.com/TransformerLensOrg/TransformerLens/blob/v2.9.1/transformer_lens/HookedTransformer.py) 的 gpt2 正态初始化，标准差为 $0.8/\sqrt{32}$。AbstractAttention 注册 Q、O，Attention 再注册 K、V，故按 E、P、Q、O、K、V、U 顺序初始化。偏置固定为零。使用纯 PyTorch FP32 仅算末位 query 和读出，有限值 log1p 损失同 [gbmi.utils.log_softmax](../upstream/code/gbmi/utils/__init__.py)。这保留单层最终位置的实数公式，改变了中间张量形状、框架与浮点归约顺序，不承诺复原原权重的比特表示。每步日志为更新前批次统计，manifest 中 train 和 test 为最终权重重新评估。test 是独立随机流，允许偶然重复训练序列。

    .venv/Scripts/python.exe -m scripts.train --limit 1
    .venv/Scripts/python.exe -m scripts.train

首条跑 123，第二条校验已有记录并补充 124、125。训练耗时字段 wall_s 与 cpu_s 覆盖 3000 步及批次日志生成。初始化、数据生成、优化器构造及训练后的两组评估分别保存在 setup 和 evaluation 字段。Windows 峰值覆盖到该模型评估结束。
