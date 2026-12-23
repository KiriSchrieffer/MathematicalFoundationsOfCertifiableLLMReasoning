# 秩 9 的补证

沿用 [LARGE](LARGE.md) 的标准化及符号。本页证明 $r=9,\ c=1/2$，并排除 $y>0$ 的等号。若有反例，取半完全正权最小支撑，$t\ge9,\ m>0$。这里 $\gamma=1,\nu=0$。由 (L3) 得 $t\le k\le10$。$k\le9$ 会迫使 $H=Q$，与 $e^\top H e=1+m$ 矛盾。故 $k=10$。

## 1　近均匀性及二步有向路径

置
$$
 \Delta=a-m^2,\qquad
 \mu=\sum_i x_i o_i p_i,\qquad
 U_0(m)=m^3/2-(8-m)m^4/8 .
$$
因为 $o_i+p_i=4d_i$ 且 $g=Ke$ 在 $e^\perp$ 内，精确地有
$$
 \|g\|^2=\frac1t\sum_i x_i(o_i-p_i)^2/4=4a-\mu/t .
$$
由 (L4)、(L5) 的直接比较，$\ell=t-1-m\ge8-m$，故
$$
      (8-m)(1-\sqrt{1-2a+m^2})\le 4a-\mu/t.
 \tag{N1}
$$
一方面，$1-\sqrt{1-2a+m^2}=(2a-m^2)/(1+\sqrt{1-2a+m^2})\ge a/(1+\sqrt{1-m^2})$，所以 $8-m\le4(1+\sqrt{1-m^2})$，平方得 $m\le8/17<1/2$。另一方面，$1-\sqrt{1-u}\ge u/2+u^2/8$ 对 $u\in[0,1]$ 成立。令 $u=2a-m^2=m^2+2\Delta$ 并保留二次项的 $m^4/8$，可得
$$
          \mu/t+(4-m)\Delta\le U_0(m).
 \tag{N2}
$$

**排除 $m\le1/9$。** 由 (N2) 有 $\Delta\le m^3/(2(4-m))$。若 $x_i\ge1/2$，则
$$
 d_i\le m+\sqrt{2t\Delta}\le 1/9+\sqrt{10/(81\cdot35)}<1/5 .
$$
两个这样的点之间不可能有 $N$ 的边。若有，任一端的邻居权重和至少为另一端权重，大于 $4/5$，这与 $o_i+p_i=4d_i<4/5$ 矛盾。因而每条边都至少有一个端点落在 $x_i<1/2$ 的集合中。此集合总权量至多为
$$
 \frac{t\Delta}{(1/2-m)^2}
 \le\frac{5m^3}{(4-m)(1/2-m)^2}<2m .
$$
最后一步代入 $m\le1/9$ 即可。所有边的权重和因此严格小于 $2tm$，与 (L1) 之前的计数恒等式矛盾。于是 $1/9<m<1/2$。

## 2　线性校正后再用秩界

令 $\lambda=1/(1-m)$，
$$
 X=B(\lambda I-\lambda^2 L)
   =\lambda V+\lambda^2\big[\operatorname{diag}(d_i-m)L-L^2\big].
$$
因为 $N$ 没有环或共存的反向边，中括号的对角线为零。注意这里的环是单点自环，长度大于二的有向圈允许存在。两项范数满足
$$
 \|\operatorname{diag}(d_i-m)L\|_F^2
       =\sum_i x_i o_i(d_i-m)^2\le4t\Delta,\qquad
 \|L^2\|_F^2\le4\mu .
$$
第二式中 $(L^2)_{ij}=\sqrt{x_i x_j}\sum_{i\to b\to j}x_b$，内部和至多为 $o_i\le4$。用四倍内部和上界其平方，再交换求和次序，得到二步路径总权量 $\mu$。

由于 $QX=X$，由 $\|Q-X\|_F^2\ge0$ 及 (N2) 得
$$
\begin{aligned}
 k&\ge2\operatorname{tr}X-\|X\|_F^2\\
 &\ge t/(1-m)-4\lambda^4 t(\sqrt\Delta+\sqrt{\mu/t})^2\\
 &\ge t/(1-m)-4\lambda^4 t(1+1/(4-m))U_0(m).
\end{aligned}
$$
第二步使用 $\sum_i x_i^2=t(1-m)$，最后一步是带权 Cauchy 不等式。

在 $1/9\le m<1/2$，有
$$
 \frac m{1-m}-\frac4{(1-m)^4}\left(1+\frac1{4-m}\right)U_0(m)>\frac19 .
$$
将左侧减 $1/9$ 后乘 $18(1-m)^4(4-m)$，得到
$$
 P(m)=9m^6-97m^5+254m^4+134m^3-290m^2+106m-8 .
$$
代入 $m=(1+h)/(9+2h)$，$h\ge0$，则 $(9+2h)^6 P(m)$ 为
$$
 143h^6+2195h^5+41072h^4+410680h^3+1701703h^2+2493607h+222372>0 .
$$
所以 $k>(10/9)t\ge10$，矛盾。整个证明仅涉及有理系数的不等式，展开核验见 [bounds.py](bounds.py)。
