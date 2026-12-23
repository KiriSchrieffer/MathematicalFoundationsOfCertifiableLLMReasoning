# 通过可加势改进未证量的全时刻比较

[审查入口](README.md) · [原 I6、I7](../RATE.md) · [局部反例搜索](local.py) · [有限决策树核对](game.py)

## 1　信息规则和主张

有 $r$ 个互不合并的同形有限积，每根有 $N$ 个等权原子。真实障碍集事先固定，总数至多 $s$，其中 $1\le r\le s\le rN$。初始状态已经核验。本证明的下界对手使所有初始根均未通过，因此也适用于把 $r$ 直接定义为已知未过根数的版本。失败表示含至少一个障碍，通过表示没有障碍。每刀在一个未过叶选择一轴，提议 $2$ 至 $L$ 个非空类，获得一个含障碍的类编号，必须将该类和其余部分分开，得到两边状态。$L\ge2$ 为整数。无免费重复问询，不允许撤销和跨叶重组。多个合法回答可选对策略最不利者。

$M_b$ 是先选知道预算 $b$ 的确定性策略、再取最坏障碍集与合法回答后的最小未证量。$M_b^\mathcal P$ 是某个固定策略在该停止预算的最坏未证量。两者都计入真实障碍。设
$$
 x=s/r,\quad \beta=(b+r)/s,\quad w=\beta\ln L,\quad
 \kappa=3/4,\quad T=1+\kappa=7/4,\quad \eta=\kappa-\ln T .
$$
以下 $\ln$ 均为自然对数。

**定理 A。** 对任意边长和整数预算 $b\ge0$，
$$
 \frac{M_b}{rN}\ \ge\
 \max\left\{\frac{s}{rN},\
 \begin{cases}
    1-w/T, & w\le\kappa,\\
    e^{\eta-w}, & w\ge\kappa .
 \end{cases}\right\}.
 \tag{A}
$$
两个分支在 $w=\kappa$ 时均等于 $1/T$。还可以同时取[原 I6](../RATE.md)及 $b\le s-r$ 时 $M_b=rN$ 的最大值。这里加强的是 I7 使用的统一指数下界 $L^{-\beta}$，没有声称式 (A) 在每个参数上严格优于保留整数初分的 I6。

**推论 B。** 若每一轴长度都是 $L$ 的整数次幂，采用原有等份逐个剥离的最浅层优先策略。令
$$
 W_L=(L-1)L^{1/(L-1)},\quad \psi_L=\frac{W_L}{e\ln L},\qquad
 \alpha_L=\begin{cases}
 2(1-\tfrac47\ln 2), & L=2,\\
 e^\eta,&L\ge3 .
 \end{cases}
$$
同一策略无需知道 $s$ 或 $b$，在任意停止点均有
$$
 \frac{M_b^\mathcal P}{M_b}\le\frac{W_L\psi_L}{\alpha_L}.
 \tag{B}
$$
二元时右端为
$$
 \frac{2}{e\ln2\,(1-\tfrac47\ln2)}
 =1.75765482649\ldots <1.758.
$$
这是一个保证上界，尚未证明为最优常数。比较对象是已知预算时的最优最坏未证格数，方向为越小越好。不能将它与以已认证净收益为分子的 [G1](../review/GENERAL.md) 直接作倒数换算。

## 2　可重复重数和端点条件

给每个未过叶一个正整数重数 $u$，总重数守恒为 $s$。初始各根的重数取 $\lfloor x\rfloor,\lceil x\rceil$，和为 $s$。每次对手指向提议中体积最大的类，其在当前叶内占比为 $p\in[1/L,1)$。在该类与补片之间分配 $k,u-k$，要求 $1\le k\le u$，有正重数的孩子报告未过，零重数的孩子报告通过。重数不对求证者可见。

这些重数是分析记账单位，同一格可承载多个单位。任何终端未过叶都至少有一个格子，先从每个这样的叶中取一个点。点数不超过 $s$。每个历史未过叶、每个被指出的类都保留非空未过后代；历史通过叶不含终态点。故只用这些点就使全部回答同时成立。对每个固定的确定性策略和预算，可以先推演这条轨迹，预先指定由此得到的障碍集并复现轨迹。证明中没有给随机算法的每个随机种子重新选择真实障碍的权限。

若另有**恰好 $s$ 个不同障碍**的承诺，以下下界也可沿用，理由需要补充。对于不超过 $s$ 的目标，直接以实际障碍数下界即可。对于严格大于 $s$ 的目标，固定为该预算所选的势参数。每个中间时刻的未证体积至少为当前势，且按累计支付的下界不少于最终目标。因此每个前缀都至少有 $s$ 个候选格且未过叶数至多 $s$，总能补全恰好 $s$ 个不同点。末端每个未过叶先取一点，在未证部分另选互异点补满即可。不能直接声称每个叶都能容纳其重数所表示的不同点。

## 3　按体积和重数定价

取任意 $\lambda>0$。对 $t>0$ 定义
$$
 f(t)=
 \begin{cases}
 t,&t\le1,\\
 1+\ln t,&t>1,
 \end{cases}
 \qquad
 h(t)=\min\{\eta,t-f(t)\}.
$$
面积 $A$、重数 $u\ge1$ 的未过叶贡献
$$
 \Phi_\lambda(u,A)
   =\lambda\{u f(t)+(u-1)h(t)\},\qquad
 t=\frac{A}{u\lambda}.
 \tag{1}
$$
$\Phi_\lambda(0,A)=0$。只要 $u>0$，$0\le h(t)\le t-f(t)$，故 $\Phi_\lambda(u,A)\le A$。总势为当前各未过叶贡献之和，永远不超过实际未证总量。

有两个关键性质。

- $g(t)=f(t)-\ln t$ 是凸且非增的。$0<t<1$ 时导数为 $1-1/t$，在 1 处接到常数段。
- $h$ 非减，$h(e^v)$ 对 $v$ 的 Lipschitz 常数至多 $\kappa$。仅在 $1<t<T$ 时有变化，其对 $\ln t$ 的导数为 $t-1\in(0,\kappa)$。

设 $a=up$、$c=u(1-p)$，两个孩子的名义重数分别为 $a,c$，实配为 $k,\ell=u-k$。对实配为正的孩子，用 $(a_i,k_i)$ 统一表示上述二元组，$t_i=t a_i/k_i$。实配为零者跳过。则
$\sum_i k_i t_i/u\le t$。由 $g$ 的凸性和非增性，
$$
 u f(t)-\sum_i k_i f(t_i)
 \ \le\ \sum_i k_i\ln(k_i/a_i)=:\mathcal K .
 \tag{2}
$$
这包括未分配给补片任何重数的情况。$\mathcal K$ 是乘以 $u$ 的二元相对熵，零份按零计。

**局部引理。** 只要 $p\ge1/L$，总能选整数 $k$，使这刀的势降不超过 $\lambda\ln L$。

**证明。** 下文把所有势除以 $\lambda$。$u=1$ 直接选 $k=1$，对数损失不超过 $-\ln p$，$h$ 无贡献。下设 $u\ge2$。

**(i) $a<1$。** 取 $k=1$。$c>u-1$，故补片的 $t_i$ 不减。所指类上 $h$ 的系数为零，总的 $h$ 损失至多 $\eta$。式 (2) 给出 $\mathcal K\le-\ln a$。因此总损失至多
$$
 -\ln a+\eta\le \ln L-\ln u+\eta<\ln L.
$$

**(ii) $a\ge1,\ c\le3/8$。** 取 $k=u$。唯一留下的孩子 $t_i=pt$，总损失至多
$$
 [u+(u-1)\kappa]\ln(1/p)
 \le [u+(u-1)\kappa]\frac{c}{u-c}
 \le (1+\kappa)c\le21/32<\ln2 .
$$
第二个不等号用 $c(1+\kappa)\le\kappa$。

**(iii) $a\ge1,\ 3/8<c<1$。** 取 $k=u-1$、$\ell=1$。此时 $h$ 同样至多损失 $\eta$。由 Bernoulli 不等式，
$$
 \mathcal K=-\ln c-(u-1)\ln\!\left(1+\frac{1-c}{u-1}\right)
 \le-\ln[c(2-c)]\le-\ln(39/64)<1/2.
$$
故总损失小于 $1/2+\eta<\ln2$。

**(iv) $a,c\ge1$。** 取最接近 $a$ 的整数 $k$，此时两实配份都至少为 1。暂将超额分配的一侧记为名义 $z>0$、实配 $n=z+\delta$，另一侧为名义 $m+\delta$、实配 $m$，其中 $0\le\delta\le1/2$。由
$$
 X\ln(X/Y)-X+Y\le\frac{(X-Y)^2}{2\min(X,Y)},\qquad X,Y>0 ,
$$
得到 $\mathcal K\le\delta^2/(2z)+\delta^2/(2m)$。所用标量不等式来自在 $X=Y$ 处积分二阶导数 $1/X$。

两侧 $h$ 的系数之和比切分前少 1。欠配一侧的 $t_i$ 上升，不能增加损失，超配一侧的损失由对数 Lipschitz 控制。因此加上 $h$ 后，
$$
 \begin{aligned}
 \frac{\Delta\Phi}{\lambda}
 &\le \frac{\delta^2}{2z}+\frac{\delta^2}{2m}
        +\eta+\kappa(n-1)\ln(n/z) \\
 &\le \eta+\kappa\delta+\frac{\delta^2}{2m}
        +\frac{\delta}{z}\left(\frac{\delta}{2}-\kappa(1-\delta)\right) \\
 &\le\eta+\frac38+\frac18<\ln2 .
 \end{aligned}
$$
第二步用 $\ln(n/z)\le\delta/z$。最后一行用 $m\ge1$ 与括号非正。这一合并保留了超配一侧的 $1/z$ 项；若对相对熵和 $h$ 分别取粗上界，常数可能不够。

常数可完全用有理式认证。$\ln2>2/3>21/32$，$e^{1/2}>79/48>64/39$，而
$$
 \ln(7/2)>2\sum_{i=0}^3\frac{(5/9)^{2i+1}}{2i+1}
          =\frac{41893120}{33480783}>\frac54.
$$
于是 $\eta+1/2=5/4-\ln(7/4)<\ln2$。所有分支均得证。$\square$

## 4　初始重数不整除时的全局界

令 $u_i$ 为最初分配，$\rho=N/(x\lambda)$。付费最多 $b$ 步后，由局部引理，
$$
 M_b\ge
 \lambda\Big[\sum_i u_i f(\rho x/u_i)
        +\sum_i (u_i-1)h(\rho x/u_i)-b\ln L\Big].
 \tag{3}
$$
取 $\rho\ge T$，即 $\lambda\le N/(Tx)$。不能由此断定每一根都已经进入 $h=\eta$ 段，因为较大整数组可能有 $u_i>x$。下列两项校正控制这处误差。

记 $D_0=\sum_i u_i\ln(u_i/x)/s$。令 $x=\lfloor x\rfloor+\theta$，$0\le\theta<1$。均衡重数的方差为 $\theta(1-\theta)\le1/4$，由 $\ln y\le y-1$，
$$
 D_0\le\frac1{sx}\sum_i(u_i-x)^2\le\frac1{4x^2}.
$$
另一方面由 $h$ 的单调性和 Lipschitz 性，
$$
 \begin{aligned}
 \sum_i(u_i-1)\,[\eta-h(\rho x/u_i)]
 &\le\kappa\sum_{u_i>x}(u_i-1)\ln(u_i/x)\\
 &\le\kappa\sum_{u_i>x}(u_i-x)
   =\kappa r\theta(1-\theta)\le\kappa r/4 .
 \end{aligned}
$$
最后一个估计用 $u_i-1\le x$。对 $f$ 使用 $f(t)\ge1+\ln t$，将两式代入 (3)，
$$
 \frac{M_b}{s\lambda}
 \ge 1+\ln\rho+\eta-w+
       \frac{\ln L-\eta-\kappa/4}{x}-D_0
 \ \ge\ 1+\ln\rho+\eta-w .
 \tag{4}
$$
最后一步因为 $x\ge1$ 且 $\ln L>\eta+1/2>\eta+\kappa/4+1/4$。现在取
$\rho=T$（$w\le\kappa$）或 $\rho=e^{w-\eta}$（$w\ge\kappa$），两种都有 $\rho\ge T$。注意 $s\lambda=rN/\rho$，式 (4) 就是定理 A；另一个 $s$ 下界由确实放满 $s$ 个不同障碍取得。$\square$

## 5　在线残量与完整识别

当 $b\ge s-r$ 时 $w\ge\ln L$。定理 A 右端的分段函数乘 $e^w$ 后，在 $w\le\kappa$ 的导数为 $e^w(\kappa-w)/T\ge0$，之后恒为 $e^\eta$。由 $\ln2<3/4<\ln3$，得
$$
 M_b/(rN)\ge\alpha_L L^{-\beta}.
 \tag{5}
$$
在 $b\le s-r$ 时，原上下限已相合，最坏残量为 $rN$。对 $s<rN$，要保证每个合法配置完整识别，必须有 $b\ge s-r+1$ 且 $M_b\le s$。结合式 (5) 有必要条件
$$
 b\ge s\log_L(rN/s)+s\log_L\alpha_L-r .
$$
这个条件本身不是充分性结论。若 $rN/s\ge T$，从定理 A 还可知必须 $w\ge\kappa$，此时上式中 $\ln\alpha_L$ 可替换成 $\eta$。$s=rN$ 时最坏残量直接为 $rN$，不能从 $M_b\le s$ 推断每个较稀疏配置也已完整识别。

按[原 I7](../RATE.md) 的同一算法和分层估计，有
$$
 M_b^\mathcal P\le \max\{s,\ rN\, W_L\psi_L L^{-\beta}\}
 \qquad(b\ge s-r).
$$
饱和项必须保留。由 $W_L\ge L,\ \psi_L\ge1,\ 1<\alpha_L<2$，结合 (5) 与 $M_b\ge s$ 得推论 B。二元常数的严格上界可用
$$
 e>109601/40320,\qquad \ln2>53056/76545 .
$$
右侧分别为八阶正指数部分和和四项对数部分和。由于 $y(1-4y/7)$ 在 $0\le y\le3/4$ 递增，得到
$$
 \frac{2}{e\ln2(1-4\ln2/7)}
 < \frac{51677588560500}{29401228771339}
 <879/500.
$$

**可反驳的限制。** 如果改成可免费返回完整障碍坐标，或先看完整权重并允许直接算出障碍位置，势对手不能任意选择最大类。若算法有私有随机数而配置必须先于随机数固定，不能令每个随机分支选择自己的一套末端点。若允许在不支付切分的情况下自由询问多个候选划分，原来的反馈树也不再适用。
