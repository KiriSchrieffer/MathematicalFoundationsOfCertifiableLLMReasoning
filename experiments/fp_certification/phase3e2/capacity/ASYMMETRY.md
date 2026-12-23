# 可认证矩形的稳定性　非对称损失的加强

[先前的连续界与精确整数极值](RANK.md) · [独立审查](asym_review/) · [统一资源模型](../THEORY.md)

令 $A\in[0,1]^{n\times n}$ 对角为零，实秩至多 $r\ge2$，$w_i\ge0,\sum_i w_i=1$。定义质量与两种损失
$$
 p=\sum_{i,j}w_i w_j A_{ij},\qquad
 a^2=\sum_{i<j}w_i w_j(A_{ij}-A_{ji})^2,\qquad
 q=\sum_{i,j}w_iw_j A_{ij}(1-A_{ij}).
$$
对于零一矩阵，$a^2$ 恰为只接受一个方向的无序对的乘积权重，$q=0$。对 $n<r$ 在末端补零点和零权。令 $z_i=\sqrt{w_i}$，$Y=\operatorname{diag}(z)A\operatorname{diag}(z)$。取任一包含 $Y$ 的列空间的 $r$ 维正交投影 $P$，$u=\|Pz\|^2$。

**加强定理。**
$$
 1-\frac1r-p\ \ge\
 q+\frac{r-2}{2(r-1)}a^2+
 \left(1-\frac1r\right)(1-u)^2.
 \tag{A1}
$$
对 $a>0$ 有 $1-1/r-p>q+(r-2)a^2/(2(r-1))$。在 $r>2$ 时，原系数 $(r-2)/(3r-4)$ 可统一提高，且原整数极值及等号分类不变。

**证明。** 令 $M=Pzz^\top-(u/r)P$，有 $\langle Y,M\rangle=p$，$\|M\|_F^2=u-u^2/r$，$\|Y\|_F^2=p-q$。前两式分别用 $PY=Y$、$\operatorname{tr}Y=0$ 和 $P^2=P=P^\top$。令 $b^2=u(1-u)$，则有精确恒等式
$$
 1-\frac1r-p=q+\|Y-M\|_F^2+
 \left(1-\frac2r\right)b^2+
 \left(1-\frac1r\right)(1-u)^2 .
$$
按 $\operatorname{im}P\oplus\ker P$ 取正交坐标，令 $z=(x,y)$，有
$$
 Y=\begin{pmatrix}B&C\\0&0\end{pmatrix},\qquad
 M=\begin{pmatrix}xx^\top-(u/r)I&xy^\top\\0&0\end{pmatrix}.
$$
记 $v=\|C\|_F$。由反对称部分的 Frobenius 范数在正交换基下不变，
$a^2=2\|\operatorname{skew} B\|_F^2+v^2$。第一个区块保留反对称部分，第二个区块保留**完整**距离，故
$$
 \|Y-M\|_F^2\ge(a^2-v^2)/2+(v-b)^2 .
$$
取 $\gamma=1-2/r$，配方得
$$
 (v-b)^2+\gamma b^2
 =(1+\gamma)\left(b-\frac{v}{1+\gamma}\right)^2+
 \frac{r-2}{2(r-1)}v^2.
$$
因为 $v^2\le a^2$ 且最后系数小于 $1/2$，相加即得 (A1)。若忽略最后的投影项还想取等，须有 $u=1$，故 $b=0$。配方取等须 $v=0$，余项又要求 $a=0$。证毕。

**证据含义。** 在两个轴等大、相同乘积分布的对角障碍中，接受关系若由 $k$ 个矩形不交并形成，其实秩至多 $k$。按轴切分时还可用 [展平界](../PROOFS.md) 的 $b_i+1$。任选这些上界中不小于 2 的适用者作 $r$。若覆盖距 $1-1/r$ 至多 $\varepsilon$ 且 $r>2$，则单向接受的不对称无序对的权重至多 $2(r-1)\varepsilon/(r-2)$。这是对接近极值的证据的必要条件。若直接将随机化混合输出矩阵放入式中，必须重新证明混合后的秩预算，不能拿各次秩上限替代。

**常数上限。** $n=4k$，令 $S$ 为 $k$ 个不交四循环的置换矩阵。$A=J-I-S$ 是零对角二值矩阵。在全 1 方向特征值为 $n-2$，在其正交补上等于 $-I-S$，核由各四循环的交替正负向量张成，故秩 $r=3k$。取均匀分布，有 $p=1-2/n$，$a^2=1/n$。所以
$$
 (1-1/r-p)/a^2=2/3.
$$
任何只看秩的单向罚系数在 $r=3k$ 上都不能超过 $2/3$。特别是 $k>2$ 时，直接把系数提到 $1-2/r$ 会被否定。本定理未证明最优罚系数。
