# 扩展估计量的两项独立风险

**审计结论**　[论文表 2–5](https://arxiv.org/pdf/2406.11779v14#page=17) 中的 Brute force 行采用 importance sampling。核对公开代码后，可定位到两个独立问题。大分层中的输入生成偏向多次出现次大值的序列。缓存推理的逐位置平移会抵消位置注意力。故将这些行保留为作者发布的抽样估计。不能直接当作原始模型在均匀输入上的精确准确率，也不能凭下表的分布差异推断实际准确率被抬高了多少。

本审计使用逐行源码、组合计数与已有的缓存推理反例。没有重新运行扩展的作者采样程序。分布间的距离由有限求和计算，未模拟模型预测。

## 1　识别实际调用链

核对了[主代码驱动](https://github.com/JasonGross/guarantees-based-mechanistic-interpretability/blob/fb5b181d52930127b65a6b412e58263988731fc0/notebooks_jason/max_of_K_all_models.py#L1128-L1167)与[带数据仓库驱动](https://github.com/JasonGross/guarantees-based-mechanistic-interpretability-with-data/blob/692543e2151a248b94a602b09f3072d4bde03374/notebooks_jason/max_of_K_all_models.py#L1128-L1167)。两份 notebook 文件哈希不同，但这里的调用链、默认预算和种子派生相同。根据[主树](../upstream/tree.json)与[带数据树](../upstream/tree-with-data.json)，下列组件的 Git blob 在两个版本一致。

|组件|Git blob|
|---|---|
|[importance_sample_cubic.py](../upstream/code/gbmi/exp_max_of_n/verification/importance_sample_cubic.py)|05bd0e6ad6c85cd292cb0f29c29423a213f0915d|
|[brute_force.py](../upstream/code/gbmi/exp_max_of_n/verification/brute_force.py)|d03e034a3438ccf90e8276b6354bc5e4f0148e9e|
|[sequences.py](../upstream/code/gbmi/utils/sequences.py)|4b23a116fcbecde51d6df81b0c1924caad5acae7|
|[verification_tools/l1h1.py](../upstream/code/gbmi/verification_tools/l1h1.py)|01e83f6e712f947d0ab6f78943a457f56a5c97a5|

在 **max_of_K_all_models.py** 中，关闭全枚举时，第 277–288 行按长度设置每层预算 $B$，第 1142–1166 行传入 *reseed(seed, "importance_sample")* 及 *(N_SAMPLES_PER_KEY, "per_key")*。分派函数 **importance_sample** 第 306–354 行据此使用 **sample_include_all_keys**。第 176–223 行的批处理按给定权重求准确率和损失，调用 **run_model_cached**，外层函数最后除以权重总和。导出 CSV 的 num_correct 与 num_incorrect 则是不加权的样本计数。

另外两条路径需分清。

- 传整数时调用的 **sample** 随机选 $m,q,c,h$，为抽出的序列乘上层大小，却没有除以抽该层的概率。其 $m=0$ 或 $c=0$ 分支在关闭归一化时仍给 $1/v^k$。同文件 **probability_mass_for** 的 $c=0$ 分支返回 1。均不用于上述逐层估计。驱动第 1332–1366 行估计指令数时传整数，这不会把整数采样分支变成表中准确率的来源。
- [固定 Max-of-4 驱动](../upstream/code/notebooks_jason/max_of_4_all_models.py) 第 521–552 行走 **compute_batch**，[train.py](../upstream/code/gbmi/exp_max_of_n/train.py) 第 326–344 行调用模型本身。本审计发现的缓存推理风险没有直接证据可归于这条全枚举路径。Cubic 与 Sub-cubic 不通过采样计数，但以估计准确率作分母时，归一化评价可能受影响。

## 2　分层大小正确，层内分布有偏

令 $m$ 为最大 token，$q$ 为末位。$c$ 为前 $k-1$ 位中非最大值的个数，$h$ 为这些非最大值的最大者。$h$ 可以小于 $q$，它仅描述前缀。$c=0$ 时该层恰有一个输入。$c>0$ 时 $0\le h<m$，若 $c=k-1$ 则必须 $q=m$。[层枚举](https://github.com/JasonGross/guarantees-based-mechanistic-interpretability/blob/fb5b181d52930127b65a6b412e58263988731fc0/gbmi/exp_max_of_n/verification/importance_sample_cubic.py#L80-L171)及 **count_sequences** 的 strict 分支给出正确层大小
$$
D=(h+1)^c-h^c,\qquad N=\binom{k-1}{c}D .
$$
层大小不超过 $B$ 时，代码枚举比 $h$ 小的元素数、值、位置及非最大位置，故每例出现一次。层更大时，每次固定放入一个 $h$，其余 $c-1$ 个值独立均匀取自 $\{0,\ldots,h\}$，再打乱全部前缀，给每例权重 $N/(Bv^k)$。

**独立推导。** 条件于非最大位置集合，固定的那个 $h$ 会落在 $c$ 个位置之一。对任何既定序列 $t$，设其中恰有 $r$ 个前缀位置取值 $h$，可能的固定位置就有 $r$ 个。因此生成概率和目标条件概率分别为
$$
Q(t\mid m,q,c,h)=
 \frac{1}{\binom{k-1}c}\frac{r}{c(h+1)^{c-1}},
\qquad
P(t\mid m,q,c,h)=\frac{1}{N}.
$$
比值为 $rD/[c(h+1)^{c-1}]$。当 $h>0,c>1$ 时它随序列改变。层内固定权重只校正层质量。整轮权重和在精确运算下仍是 1，因此仅查权重和无法发现问题。

**最小手算例。** $k=3,m=q=2,c=2,h=1$。层内三例为 $(0,1,2),(1,0,2),(1,1,2)$。若 $B<3$，三例生成概率为 $1/4,1/4,1/2$，目标各为 $1/3$。令得分只在第三例为 1，层内期望多了 $1/6$。若取互补得分，则少 $1/6$。这展示了偏差的符号依赖被积函数。

**在扩展默认预算下也出现。** $k=5,m=q=4,c=2,h=3$ 时 $N=6(16-9)=42>30$。两个非最大值均为 3 的序列有 6 个，正确层内概率 $6/42=1/7$，生成器给 $1/4$。该差异不依赖模型、随机种子或浮点类型。

## 3　解析复核样本数和分布距离

令 $P$ 为全域均匀分布，$Q$ 为按各层真实质量混合上述层内生成器得到的分布，小层按完全枚举计。对固定 $h,c$，有效 $(m,q)$ 数为
$$
J_{hc}=\begin{cases}
v-1-h & c=k-1,\\
[v(v+1)-(h+1)(h+2)]/2 & c<k-1.
\end{cases}
$$
于是总样本数为 $v(v+1)/2+\sum_{h,c}J_{hc}\min(B,N)$。令 $p=c(h+1)^{c-1}$，按 $r$ 分组求 $Q-P$ 的正部得到总变差距离
$$
\mathrm{TV}(P,Q)=
\frac{1}{v^k}
\sum_{\substack{h,c\\N>B}}
J_{hc}\binom{k-1}{c}
\sum_{r=1}^c\binom cr h^{c-r}
\frac{\max(0,rD-p)}{p}.
$$
这里 $0^0=1$。计数与[公开 CSV](CACHE.md)的每模型样本数逐一相符。这个交叉检查支持代码对应关系。未取得逐样本执行轨迹，不能由样本数唯一确定历史运行版本。

|$k$|$v$|默认 $B$|解析样本数 = R1 每模型记录|$\mathrm{TV}(P,Q)$，近似|
|---:|---:|---:|---:|---:|
|5|64|30|5,517,815|0.028935|
|10|64|10|6,921,034|0.062066|
|10|128|10|55,301,770|0.033031|
|20|64|5|7,874,308|0.115250|

固定同一预测函数，准确率得分在 $[0,1]$ 中，其在两个分布上的期望之差绝对值至多上表 TV。这个上限不含有限次随机抽样的波动、计算误差或推理函数变化，不能当作实际偏差，更不能用作置信区间。

可用以下纯整数及有理数计算复核，无需权重或随机抽样。

```python
from fractions import Fraction
from math import comb

for k, v, budget in [(5,64,30), (10,64,10), (10,128,10), (20,64,5)]:
    pop = n = v * (v+1) // 2
    tv = Fraction()
    for h in range(v-1):
        for c in range(1, k):
            J = v-1-h if c == k-1 else (v*(v+1)-(h+1)*(h+2)) // 2
            D = (h+1)**c - h**c
            N = comb(k-1, c) * D
            pop += J*N
            n += J*min(budget, N)
            if N <= budget:
                continue
            p = c*(h+1)**(c-1)
            for r in range(1, c+1):
                count = J*comb(k-1, c)*comb(c, r)*h**(c-r)
                tv += Fraction(count*max(0, r*D-p), p*v**k)
    assert pop == v**k
    print(k, v, n, float(tv))
```

**校正方法。** 可以先选非最大位置，再按概率 $\binom cr h^{c-r}/D$ 抽 $r$，均匀选出这 $r$ 个位置填 $h$，其余填独立均匀的 $0,\ldots,h-1$。若 $h=0$ 则全部填零。也可为原提议分布的每个样本乘 $p/(rD)$，按已知目标层质量汇总。若再除以随机权重总和，则得到自归一估计，不能直接声称有限样本无偏。

## 4　缓存推理的逐位置平移

[原函数第 38–44 行](https://github.com/JasonGross/guarantees-based-mechanistic-interpretability/blob/fb5b181d52930127b65a6b412e58263988731fc0/gbmi/exp_max_of_n/verification/brute_force.py#L38-L44) 使用同一位置上的最大 token 打分作为平移量。由 [all_attention_scores](../upstream/code/gbmi/verification_tools/l1h1.py) 第 103–165 行，令已缩放分数为 $s_{i,q,t}=a_{q,t}+b_{q,i}$。实际查表时的权重正比
$$
\exp(s_{i,q,t_i}-s_{i,q,m})=\exp(a_{q,t_i}-a_{q,m}).
$$
分子分母归一化后，原本随位置变化的 $b_{q,i}$ 消失了。只有减去与 $i$ 无关的公共量才保持 softmax。位置贡献仍可能经末位查询与 PVOU 影响输出，因此也不能把这一步等同于删去全部位置编码。

**独立对照。** [已有程序](../verification/reference.py) 以 seed 123 的 Max-of-4 权重截取 8 个词表项，预填原式及公共平移缓存，调用官方函数体并与直接推理比较。[记录](../results/shift.json) 中 4,096 例有 339 个 argmax 不同。输入 $(0,0,5,0)$ 给出最大 logit 绝对差约 0.649，改用末位的同一参考分数后全域最大绝对误差约 $2.13\times10^{-14}$。这一个输入的 argmax 未必改变，339 是整个截断域的计数。该截断例只证明函数可改变输出，不能用其频率估计完整模型的影响。

相应地，把缓存预测的正确指示记作 $f_{\rm cache}$，原始预测为 $f$，则
$$
|\mathbb E_Q f_{\rm cache}-\mathbb E_P f|
\le \mathrm{TV}(Q,P)+P(\arg\max\ell_{\rm cache}\ne\arg\max\ell).
$$
这是分开解释两项风险的一种界。要估计具体影响，应分别控制样本来源和推理实现。项目的均匀抽样配合保留位置分数的推理，能提供独立的准确率估计。它与作者历史带权估计须分别列示。
