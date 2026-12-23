# 加权半完全支撑上的补秩与大秩加强

[审查结论及原假设](README.md) · [秩 9 的端点](NINE.md) · [精确有理式核验](bounds.py)

在零对角二值条件下，下面给出 $r\ge9$ 可用系数 $1/2$ 的证明，以及严格超过 $1/2$ 的两种显式保证。第 2 节只用秩上升恰一的结构。第 3 节进一步用到了零方向对 Gram 矩阵的限制，得到大秩下不随秩趋零的改进。没有证明极值常数达到 $2/3$。

## 1　标准化

设 $c=\gamma/(1+\gamma),\ \gamma>0,\ \nu=(\gamma-1)/2$。若 $\tau-cy<1/r$，由 [支撑缩减](README.md) 可在某个正权半完全支撑上取得全局最小值。以下也允许带 $y>0$ 的等号极小点。写 $D=J-A=I+N$，$N$ 无对角，每对相反方向至多一条非零。与小秩核对一样，
$$
 \tau-cy=w^\top S w,\quad S=I+\frac{N+N^\top}{2(1+\gamma)} .
$$
令 $t=1/(w^\top S w)\ge r,\ x_i=tw_i$。内点必要条件 $Sx=\mathbf1$ 给出 $0<x_i\le1$。记 $d_i=1-x_i$，用 $o_i=\sum_j N_{ij}x_j,\ p_i=\sum_j N_{ji}x_j$ 表示有向邻接的权重。则
$$
 \sum_i x_i=t,\qquad o_i+p_i=2(1+\gamma)d_i .
$$
记 $m=\sum_i x_i d_i/t,\ a=\sum_i x_i d_i^2/t$。于是 $0<m<1,\ m^2\le a\le m$。$m=0$ 时没有方向不一致，直接归入对称情形。另有
$$
 \sum_i x_i^2=t(1-m),\qquad
 \sum_{i\to j}x_i x_j=t(1+\gamma)m .
$$
若 $c\le1-2/r$，正不对称极小点不能含 $r$ 阶双向团。Motzkin–Straus 的推论 $q_0+2y\ge1/(r-1)$ 因而给出
$$
         1+(1+2\gamma)m\ge t/(r-1),\qquad
         t/m\le(1+2\gamma)r(r-1).
 \tag{L1}
$$
后一式用到了 $t\ge r$。

以下局部记号都用缩放后的 $x$。令 $z_i=\sqrt{x_i},\ e=z/\sqrt t,\ V=\operatorname{diag}(x)$，以及
$$
 L=\operatorname{diag}(z)N\operatorname{diag}(z),\quad
 B=V+L,\quad Y=t ee^\top-B,\quad H=(B+B^\top)/2,\quad K=(B-B^\top)/2 .
$$
因此 $\operatorname{rank}Y\le r,\ k=\operatorname{rank} B\le r+1$。利用没有反向共存的边，有
$$
 \operatorname{tr}H=t,\quad \|H\|_F^2=t+\nu t m,\quad
 H e=\big(I+\gamma\operatorname{diag}(d)\big)e,\quad
 (K e)_i=(o_i-p_i)e_i/2 .
 \tag{L2}
$$
对于投影 $Q$ 到 $B$ 的列空间，$\langle Q,H\rangle_F=\operatorname{tr}(QB)=t$，所以
$$
 \|H-Q\|_F^2=k-t+\nu t m .
 \tag{L3}
$$
若 $k\le r$ 且 $\gamma=1$，则 $t\ge r$ 已迫使 $t=k,\ H=Q$。这与 $e^\top H e=1+m>1$ 矛盾。

## 2　补秩上升恰一的检验

本节先设 $\gamma\ge1$，并设
$$
 L_0=\gamma^2-\nu(1+2\gamma)r(r-1)>0.
$$
若 $k\le r$，由 (L3) 和 $e^\top H e=1+\gamma m$ 知
$$
 \gamma^2 m^2\le\|H-Q\|_F^2\le\nu t m
 \le(\gamma^2-L_0)m^2,
$$
矛盾。故只需考虑 $k=r+1$。在这种情形，$e$ 必属于 $B$ 的列空间。因为该空间包含在 $\operatorname{im}Y+\operatorname{span}(e)$ 内，而后者维数至多 $r+1$。

按 $\mathbb R e\oplus e^\perp$ 写
$$
 B=\begin{pmatrix}h&(f-g)^\top\\f+g&C\end{pmatrix},
 \qquad Q=\begin{pmatrix}1&0\\0&Q_0\end{pmatrix},\qquad F=(C+C^\top)/2 .
$$
有 $h=1+\gamma m,\ \|f\|^2=\gamma^2(a-m^2),\ \|g\|^2\le(1+\gamma)^2a$，且 $Q_0$ 是秩 $r$ 的投影。由 (L1) 至 (L3)，
$$
 \|F-Q_0\|_F^2
   =r+1-t+\nu t m-\gamma^2(2a-m^2)
   \le 1-L_0 a .
 \tag{L4}
$$
令 $\ell=t-h>0$。消去 $Y$ 左上角 $\ell$ 得
$$
        \operatorname{rank}\left(C+(f+g)(f-g)^\top/\ell\right)\le r-1 .
$$
故存在 $Q_0$ 像空间内的单位向量 $v$，在括号中矩阵的左核内。记 $q=v^\top F v$，则
$$
 1-\sqrt{1-L_0a}\le q
 =\frac{(v^\top g)^2-(v^\top f)^2}{\ell}
 \le\frac{(1+\gamma)^2 a}{\ell}.
 \tag{L5}
$$
因 $a>0$，左边严格大于 $L_0a/2$，故只要
$$
          L_0(r-1-\gamma)\ \ge\ 2(1+\gamma)^2
 \tag{L6}
$$
就矛盾，证明所求系数。该证明也排除了正不对称等号点。

**显式选择。** 当 $r\ge10$，令 $\beta=(r-10)/(r-2)\in[0,1)$，$\epsilon=\beta/(2r(r-1))\le\beta/180$，$\gamma=1+\epsilon$。则
$$
 L_0\ge1-(3+2\epsilon)\beta/4\ge1-4\beta/5 .
$$
另一方面
$$
 \frac{2(1+\gamma)^2}{r-1-\gamma}
 =(1-\beta)\frac{(1+\epsilon/2)^2}{1-\epsilon/(r-2)}
 \le(1-\beta)(1+2\epsilon)\le1-4\beta/5.
$$
中间一步由 $r-2\ge8$ 和 $\epsilon\le1/180$ 展开即得。此选择也满足 $c<1-2/r$。因此对 $r=10$ 得系数 $1/2$，对 $r>10$ 已严格大于 $1/2$。若 $r=9$，$\gamma=1$，(L5) 还留少量间隔，见 [端点补证](NINE.md)。

## 3　由每对方向至少一个零得到不衰减的改进

本节使用 $\gamma\ge1$。令 $P$、$P'$ 分别投影到 $Y$、$Y^\top$ 的列空间。记
$$
 \delta=\|(I-P)z\|^2,\quad \delta'=\|(I-P')z\|^2,\quad
 C_\gamma=\gamma^2+(1+\gamma)^2,\quad d_*=\frac{C_\gamma}{(t-1)^2}.
$$
注意 $P$ 不必等于上一节的 $Q$。用 $(I-P)Yz=0$ 和 $Yz=(t-1)z-(B-I)z$，对转置也同样做，因 $(Bz)_i=(x_i+o_i)z_i$，有
$$
 \frac{\delta+\delta'}{2}
 \le\frac{1}{(t-1)^2}\sum_i x_i
       \left(\gamma^2 d_i^2+\frac{(o_i-p_i)^2}{4}\right)
 \le d_*\, t m .
 \tag{L7}
$$
又因 $(I-P)B=(I-P)zz^\top$，
$$
 \|(I-P)B\|_F^2=t\delta,\qquad
 \|P-H\|_F^2=\operatorname{rank}Y-t+2\delta+\nu t m\le2\delta+\nu t m .
$$
后式使用 $\operatorname{tr}(PB)=t-\delta$。有 $\|B\|_{\rm op}\le2\|H\|_{\rm op}\le2(1+\gamma)$。第一步由逐元 $0\le B\le2H$ 对任意实向量取逐元绝对值得到；第二步由 $H$ 非负对称且 $He\le(1+\gamma)e,\ e>0$，按相似的非负矩阵最大行和估计。

记 $\mathcal E=\{\|(I-H)B\|_F^2+\|B(I-H)\|_F^2\}/2$。把 $(I-H)B=(I-P)B+(P-H)B$ 及其转置版本放在两个矩阵的正交直和中用三角不等式，则
$$
                  \mathcal E/(tm)
 \le\left(\sqrt{td_*}+2(1+\gamma)\sqrt{2d_*+\nu}\right)^2 .
 \tag{L8}
$$

对称矩阵 $G$ 记 $\operatorname{off}(G)=\sum_{i\ne j} G_{ij}^2$。若 $i\ne j$ 且 $B_{ij}=0$，则
$$
 |[(I-H)B]_{ij}|=(HB)_{ij}
     =\big((B^2)_{ij}+(B^\top B)_{ij}\big)/2\ge(B^\top B)_{ij}/2 .
$$
每个无序对可选至少一个这样的方向，故 $\operatorname{off}(B^\top B)\le8\|(I-H)B\|_F^2$。转置同理。置 $E=\{\operatorname{off}(B^\top B)+\operatorname{off}(BB^\top)\}/2$，有 $E\le8\mathcal E$。

反向估计使用 $\|BB^\top-P\|_F^2\ge0$，即
$$
 \|BB^\top\|_F^2\ge2\|B\|_F^2-2t\delta-\operatorname{rank}Y .
$$
另一项用 $P'$。注意 $\|B\|_F^2=t(1+\gamma m)$。对角平方和的两侧平均至多为
$$
 \sum_i x_i^2\left((1+\gamma d_i)^2+(o_i-p_i)^2/4\right)
 \le\sum_i x_i(1-d_i)(1+2\gamma d_i+C_\gamma d_i^2).
$$
相减并逐项展开得
$$
\begin{aligned}
 E/(tm)&\ge\frac1{tm}\sum_i x_i d_i
      \left(1-(2\gamma^2+1)d_i+C_\gamma d_i^2\right)-2td_*\\
       &\ge 1-\frac{(2\gamma^2+1)^2}{4C_\gamma}-2td_* .
\end{aligned}
\tag{L9}
$$
结合 (L8)，只要下式成立，就得到矛盾。
$$
  8\left(\sqrt{td_*}+2(1+\gamma)\sqrt{2d_*+\nu}\right)^2+2td_*
  <1-\frac{(2\gamma^2+1)^2}{4C_\gamma}.
 \tag{L10}
$$
固定 $\gamma$，左边在 $t>1$ 时随 $t$ 递减，所以只须在 $t=r$ 检验。对于 $r\ge256$ 取 $\gamma=1025/1024$，对于 $r\ge512$ 可改用 $\gamma=385/384$。若 $r\ge1024$ 或 $r\ge131072$，还可分别取 $501/499$ 或 $251/249$。四项均满足 (L10)，具体有理核验见 [bounds.py](bounds.py)。系数依次为 $1025/2049$、$385/769$、$501/1000$ 和 $251/500$。计算不主张这些数值已最优。该结论用到二值、无共存反向边、正权极小点和实正交投影；随意删去任何条件都需要另证。

## 4　秩 6、7、8 的系数

在 (L1) 至 (L3) 中改用 $0<\gamma<1$，记 $\eta=(1-\gamma)/2=-\nu$。此时 $\|H-Q\|_F^2=k-t-\eta tm$，若 $t\ge r$ 且 $m>0$，必有 $k=r+1$。第 2 节投影与 Schur 补的构造仍有效，但不应用含 $\nu$ 的 (L4) 不等式，因为此时它的符号发生变化。

设 $s=a/m\in[m,1]$，本节的 $s$ 只是局部变量。令 $d=r-1-\gamma m,\ B_*=(1+\gamma)^2,\ C=B_*/d$。在所得单位向量 $v$ 上，
$$
\begin{aligned}
 \|F-Q_0\|_F^2&\le1-m(\eta r+2\gamma^2s-\gamma^2m),\\
 v^\top Fv &\le Csm .
\end{aligned}
$$
因为 $r\ge6$ 且 $\gamma<1$，有 $C<1$。故 $(1-Csm)^2\le\|F-Q_0\|_F^2$，即
$$
 \Phi(s,m)=\eta r-\gamma^2m+2(\gamma^2-C)s+C^2s^2m\le0 .
$$
若下面两个多项式在 $[0,1]$ 上严格为正，则 $\partial\Phi/\partial s>0$ 在 $s\ge m$ 上成立，且 $\Phi(m,m)>0$，发生矛盾。
$$
 P_1(m)=\gamma^2 d^2-B_*d+B_*^2m^2,\qquad
 P_2(m)=(\eta r+\gamma^2m)d^2-2B_*md+B_*^2m^3 .
$$

将 $[0,1]$ 均分为 $N$ 段，每段令 $m=(j+(j+1)h)/(N(1+h))$，$0\le j<N,\ h\ge0$。乘 $(1+h)^{\deg P_i}$ 后逐个系数检查正性，右端点由正首项给出。下表是各多项式在全部分段中的最小系数，均为有理数。可据二项式展开直接复核，或执行 [bounds.py](bounds.py)。

|$r$|$\gamma$|$c$|$P_1$ 段数及最小系数|$P_2$ 段数及最小系数|
|---:|---:|---:|---|---|
|6|$7/8$|$7/15$|2，$1345/1024$|4，$7427/65536$|
|7|$16/17$|$16/33$|1，$2682/289$|8，$9412861/42762752$|
|8|$50/51$|$50/101$|1，$5677/289$|16，$30102107/1026306048$|

所以在这三个秩上，上述相应系数都成立，且有正不对称量时严格。此法只给充分条件，没有证明该范围中 $1/2$ 不能成立。
