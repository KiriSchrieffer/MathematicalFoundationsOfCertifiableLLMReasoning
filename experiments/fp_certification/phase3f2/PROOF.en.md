# Why the FC2.1 checker can certify bounds and exact optima

[Project guide](README.md) · [中文原文](PROOF.md) · [Gap analysis](../phase3f/ATTRIBUTION.en.md) · [Verification audit](AUDIT.en.md)

How many correct predictions can a proof cover if it must accept whole groups of inputs? This question has two parts. A single input may be impossible to separate from failures. Even when several inputs can each be separated, they may require different orders of the symbols. The first part has a short set-theoretic answer. The second requires optimizing over orders.

This note gives the arguments behind the [FC2.1 verifier](rankcheck/api.py) at the [research snapshot](https://github.com/KiriSchrieffer/MathematicalFoundationsOfCertifiableLLMReasoning/tree/0f49314910b49ec66613df6f8909b7c10b49663b/experiments/fp_certification/phase3f2). All optimality claims concern the grouping rule below. They impose no upper bound on a proof system that can split groups.

## 1. The task, an obstruction and its converse

A word $x$ of length $K$ over a vocabulary of size $V$ belongs to $\mathcal D=\lbrace 0,\ldots,V-1\rbrace^K$. The model has one transformer layer with one attention head. At the last position it computes one score (logit) per symbol. Its target is $m=\max_i x_i$. The prediction is **strictly correct** if $\widehat y_m(x)\gt \widehat y_j(x)$ for every $j\ne m$. A tie for first place counts as a failure. Write $P$ for the set of strictly correct inputs under the fixed floating-point evaluation in Section 2.

Partition the words into blocks, called *roots* in the code. The key $r=(q,m,n)$ records the last symbol $q$, maximum $m$ and number $n$ of positions **among the first $K-1$** whose symbol is below $m$. For a word in this block let its *support* $S$ be the set of distinct smaller symbols in that prefix. Choose one total order on $\lbrace 0,\ldots,m-1\rbrace$ for the block. For nonempty $S$, group all words by the rank of the last member of $S$ in that order. Accept or reject the entire rank. Only groups consisting entirely of strictly correct words may be accepted. An empty $S$ has its own singleton block.

### A hypothetical example

Suppose the model is strictly correct on $(1,2,3,3,3)$ and fails on both $(1,1,3,3,3)$ and $(2,2,3,3,3)$. All three have key $(3,3,2)$. Their supports are $\lbrace 1,2\rbrace$, $\lbrace 1\rbrace$ and $\lbrace 2\rbrace$. If 1 comes last among 1 and 2, the first word shares a rank with the second. Otherwise it shares a rank with the third. Even an exact table of predictions cannot make that rank safe.

### Union criterion for individual coverage

Fix a block and let $F$ be the set of supports of **all** failing words in that block. One failing word suffices to put a support in $F$, even if other words with that support are correct. For a correct word with nonempty support $S$, every order places it in a group with a failure **if and only if**

$$
S=\bigcup_{E\in F, E\subseteq S} E .
$$

**Proof.** Under equality, take any order and let $a$ be the last member of $S$. Some failing support $E\subseteq S$ contains $a$. Thus $a$ is also last in $E$ and the two words share a rank.

If equality fails, choose $a\in S$ outside the union. Place $S\setminus\lbrace a\rbrace$ first, then $a$, then all symbols outside $S$. Every word in the rank of $a$ has support contained in $S$ and containing $a$. No such support belongs to $F$. Hence this whole rank is safe. $\square$

The collision statement allows **all** total orders. For the converse to yield actual coverage we also need permission to accept a safe rank by itself, which costs at most two switches, and an exact correctness test. The criterion therefore describes individual reachability at full budget. Smaller budgets, a restricted list of orders or a conservative numerical test can prevent acceptance. One order need not realize the union of all individually reachable inputs. See the [distribution argument](../phase3f1/MEASURES.md).

### Counting words and charging switches

The admissible keys satisfy $0\le q\le m\lt V$ and $0\le n\le K-1-\mathbf{1}_{q\lt m}$, with $n=0$ if $m=0$. When $q\lt m$ the prefix must contain $m$. For $n\gt 0$ choose the $n$ low positions in $D_r=\binom{K-1}{n}$ ways, then fill them with any smaller symbols, allowing repetitions. The block contains $D_r m^n$ words. For $n=0$ it contains one. Rank $i$ has weight

$$
w_i=D_r\bigl(i^n-(i-1)^n\bigr),\qquad 1\le i\le m ,
$$

by subtracting the count using the first $i-1$ symbols from that using the first $i$. The weights increase strictly for $n\ge2$ and are equal for $n=1$.

An acceptance vector $z\in\lbrace 0,1\rbrace^m$ costs $\sum_{i=1}^{m-1}|z_{i+1}-z_i|$ cuts. There is no charge for its first bit, for the choice of order, or for the singleton case. A budget $b$ is an upper bound on this cost. Full budget permits every vector ($b\ge m-1$ for $n\gt 0$). At each budget the order may change, independently in every block. Write $C_r(b)$ for the largest count of words an admissible policy can accept with exact labels. Coverage divides the accepted count by the domain size. Strict accuracy instead counts all members of $P$ in the numerator.

## 2. What the arithmetic proves

The caller supplies seven little-endian binary32 weight matrices (`E,P,Q,K,V,O,U`), a trusted digest identifying them, a base file $B$ and, optionally, a supplement $X$. The [format](FORMAT.md) binds them to each other. The digest identifies bytes and requires an independently trusted source. The checker trusts the [specification and computing environment](TRUST.md), including its own code, compiler and flags, processor, operating system, Python, NumPy, GMP and MPFR. The producer and its labels need no such trust. Two implementations can still share a specification error.

**Evaluation order.** In FP32 (IEEE binary32), add token and position embeddings. Project the last embedding sum to a query and each sum to a key and a value. For each position, divide the query–key dot product by the rounded square root of the head width. Subtract the actual maximum of these scores, exponentiate and sum in position order. Divide each exponential by the sum, aggregate the values, apply the output matrix, add the last embedding sum as a residual and apply the readout. Products and additions round separately in binary32, with ties to even, gradual underflow and no fused multiply-add. Dot products and sums fold from zero in index order. Division, square roots and exponentials must be correctly rounded. All intermediate values must be finite and the attention denominator must be positive. See the [ordered evaluation](rankcheck/ordered.cpp) and [integer implementation](rankcheck/scalar.py). The checker accepts only supported shapes and range checks, including finite weights of magnitude at most 8. An arbitrary GPU evaluation may differ.

**Directional bounds.** The [rounding analysis](../phase3f1/FP.md) and the [S1 sufficient test](../phase3e2/scale/THEORY.md) give positionwise integers for each ordered pair of output symbols $a,j$ such that

$$
\frac{1}{Q}\sum_i g_i^{a,j}(x_i)
\le e^{M(x)-c}\widehat D(x)\bigl(\widehat y_a(x)-\widehat y_j(x)\bigr),
\qquad Q=2^{44}.
$$

Here $M(x)$ is the actual maximum attention score, $c$ bounds it by taking the largest score over allowed prefix symbols and the fixed final symbol, and $\widehat D$ is the rounded sum of shifted exponentials. The peak contributes one, so $\widehat D\gt 0$. The derivation bounds rounding along the value and residual paths, rounds the signal downward and the error allowance upward, and encloses the scaled attention factors outward. Multiplication by the common positive factor preserves the sign. Replacing $M(x)$ by $c$ **inside** the network would change the computation. For the reverse direction swap readout columns before rounding. Negating a lower bound would give an upper bound.

Define $S^-$ by requiring the forward sum for $m$ against **every** rival to be at least 16. Let $N$ contain words with **some** reverse sum at least 16. Thus

$$
S^-\subseteq P\subseteq\mathcal D\setminus N.
$$

A reverse sum of 15 misses this fixed threshold and 16 meets it. Failure of the forward test alone leaves correctness unresolved. A true tie discovered by direct point evaluation witnesses failure of strict correctness but cannot be a strict reverse S1 witness.

## 3. The base certificate

**Theorem B.** If $B$ passes, its lower and upper counts $L_r,U_r$ bound the optimum for every vector of nonnegative integer budgets $(b_r)_r$.

$$
\sum_r L_r(b_r)\le\sum_r C_r(b_r)\le\sum_r U_r(b_r).
$$

$$
\sum_r\bigl(U_r(b_r)-L_r(b_r)\bigr)
\le H=\sum_r\max_b\bigl(U_r(b)-L_r(b)\bigr).
$$

**Step 1. Check positive ranks and negative witnesses.** The [reader](rankcheck/bounds.py) requires each root exactly once, in order. It checks weight binding, peaks, permutations, masks, counts and budget breakpoints. The [batch kernel](rankcheck/panel.cpp) reconstructs the integer costs. Each claimed positive rank must pass the forward test for every placement, repetition and rival. Each negative obligation needs one strict defeat. A pure witness uses just one distinct low symbol. A mixed witness allows only the specified pair and forces the endpoint without a pure reverse witness to occur. An all-low-positions copy of that endpoint alone would contradict the pure check, so both symbols occur. A whole-block witness can have any support. Unused witnesses and safe ranks may be omitted, which can widen the interval.

To see how the kernel checks a rank, fix a rival and use a prefix consisting entirely of $m$ as the baseline. Let $x_i$ be the best increment at prefix position $i$ among allowed low symbols and $y_i$ the increment for the symbol that must occur. For $n\ge1$ let $t$ be the value at position $n$ when the $x_i$ are sorted in descending order. The greatest increment for exactly $n$ low positions with this occurrence is

$$
nt+\sum_i (x_i-t)_+ + \max_i\bigl(y_i-\max(x_i,t)\bigr).
$$

The first two terms select the top $n$ freely. Forcing position $i$ replaces $x_i$ if already selected and displaces the boundary $t$ otherwise. Maximizing over that position gives the final term. Omit it for free selection. Including the baseline, a maximum negated forward cost of at least $-15$ disqualifies a positive claim. A maximum reverse cost of at least 16 proves a strict defeat. The small-domain path enumerates low assignments directly. For an [explicit counterexample](rankcheck/exhibit.py), a separate recursion tracks the number of low positions and symbols seen, recovers a word and rival, and checks their logits with the integer evaluator.

**Step 2. Construct a lower bound.** For an order with verified positive mask $p$, write $z\preceq p$ when every suffix of $z$ has at most as many ones as the same suffix of $p$. Equivalently the $k$ ones of $z$ match, from left to right, the rightmost $k$ ones of $p$ at positions no earlier than their matches in $z$. A violation would give a suffix with too many ones. Move the corresponding labels to the selected positions in $z$ and fill the gaps with the remaining labels in their old relative order. Each selected label retains its selected predecessors and can only lose other predecessors. Its new group is therefore a subset of its old safe group.

Maximize $\sum_i w_i z_i$ subject to $z\preceq p$ and at most $b$ cuts. Take the best value over the three submitted orders at each budget to obtain $L_r(b)$. This construction uses permission to reorder. It need not preserve every previously covered word.

**Step 3. Bound every possible order.** Suppose $n\ge2$. Let $B_0$ be the labels with certified pure failures. They must be rejected. For each remaining label $a$ count the members of $B_0$ with a verified mixed failure involving $a$. Sort those counts as $f_{(1)}\le f_{(2)}\le\cdots$. Among the rightmost $\ell$ accepted labels at least one has at least $f_{(\ell)}$ such incompatible labels. They must all follow it, or its rank would contain a failure. Counting accepted positions from the right, the one at index $\ell$ is thus at most

$$
m-\ell+1-f_{(\ell)} .
$$

These distinct positions form the ones of a mask $u$. Every feasible $z$ satisfies $z\preceq u$, so maximizing under that relaxed condition gives $U_r(b)$. A verified whole-block failure forces $U_r(0)=0$, since zero cuts allow only constant vectors. For $n=1$ all ranks have the same weight and one cut separates all safe labels from the rest after reordering. For $n=0$ use the singleton's positive and negative flags directly.

**Step 4. Verify every budget.** The producer optimizes position by position. The [checker](rankcheck/logic.py) uses runs of rejected ranks. Write the zero positions of a mask as $d_1\lt\cdots\lt d_t$. The suffix constraints require ordered rejected positions at least this far right. Group consecutive obligations into runs. A run at either end costs one cut and an interior run two. The all-zero vector costs zero. For example, an interior run covering obligations $i+1,\ldots,j$ has least loss

$$
D_r\bigl(d_j^n-(d_j-j+i)^n\bigr).
$$

Its $j-i$ zeros can end at $d_j$ because the required positions increase by at least one. These placements are disjoint across runs. Touching runs save cuts. A boundary within a string of consecutive required positions can move to its end by shifting the next zero earlier without increasing loss. The [run lemma](../phase3f1/T3.md) justifies the resulting optimization. The checker compares every value and every change point.

For $n\ge2$, attaining the optimistic **position bound** at full budget forces the selected positions to equal the ones of $u$, by positive, strictly increasing weights. Their suffix constraints then agree at every budget. For $n=1$ use the count of safe labels and free reordering. This special [equality argument](../phase3f1/T1.md) does not extend to two arbitrary curves that coincide at full budget.

**Step 5. Sum over blocks.** The roots partition the domain. Restoring $D_r$ where omitted, summing their inequalities and then bounding each difference by its maximum proves the theorem without a statistical independence assumption. If both sides are optimized over the same allowed budget allocations, evaluate the lower side at the upper side's maximizer to obtain the same bound $H$ on the difference of maxima.

For a shared limit $B_{\mathrm{tot}}$, `--total` uses a multiple-choice knapsack. Start from zero-cut counts and offer mutually exclusive positive gains for each block. If identical curves first improve at cost $d$, at most $\lfloor B_{\mathrm{tot}}/d\rfloor$ copies can improve. Updating in descending budget prevents choosing two offers from the same copy. Giving every block a common cap, allocating a shared total and making irrevocable online choices are different problems.

## 4. Exact recovery

**Theorem X.** With a verified supplement, every root where the base bounds differ has its true optimum certified at every budget. The checker reports `exact` for a common cap $b$ as $\sum_r C_r(b)$. It reports `actual_gap` as $\sum_r\max_b(C_r(b)-L_r(b))$, allowing independent caps. Neither quantity revises the earlier measurement.

**Proof.** For a set of words $A$ in a root, let $\mathcal H(A)$ contain each support having at least one member outside $A$. Keep all these supports, including nonminimal ones. For a singleton with no low positions use a virtual one-label problem with no actual ordering cost. The [residual scan](rankcheck/scans.py) recomputes directional sums from the weights and obtains

$$
\mathcal K_0=\mathcal H(\mathcal D\setminus N)
\subseteq \mathcal H(P)
\subseteq \mathcal J_0=\mathcal H(S^-).
$$

Here $\mathcal K$ contains known failing supports and $\mathcal J$ contains all possibly failing supports. The [supplement checker](rankcheck/extensions.py) builds its own list of unresolved words in each undecided support. It verifies each submitted point by [integer evaluation](rankcheck/scalar.py). One nonpositive margin adds the support to $\mathcal K$. Only strictly positive margins on **all** remaining members remove it from $\mathcal J$.

Let $\mathbf V(G)$ be the vector of optimal counts when every support in $G$ blocks its last rank. Adding obstacles can only remove choices. At each stage

$$
\mathbf V(\mathcal J)\le\mathbf V(\mathcal H(P))\le\mathbf V(\mathcal K).
$$

The checker verifies a proposed class of interchangeable symbols by swapping its representative with each other member and checking that the full edge family is invariant. To recompute the optimum it instead retains symbol identities and tries the last label recursively on the induced family. An isolated label can move to the end and be accepted without decreasing any suffix count of safe positions. With no isolated labels every possible last rank is rejected. If one remaining family, after relabeling, is contained in another, the less constrained branch can realize every acceptance vector from the more constrained branch. Keep only vectors undominated under $\preceq$ and optimize rejection runs. This is valid because appending the same suffix preserves dominance, and Step 2 realizes all dominated vectors by rearrangement. See the [deletion proof and counterexamples](../phase3f1/RECOVERY.md).

The checker demands equality at **every** budget and checks a feasible permutation, switches, final member of each blocking support and payoff at each budget against $\mathcal J$. In `trace` mode it also checks the initial endpoints, prescribed support and lexicographic point order, every update, and stopping at the first equality. A `sufficient` supplement certifies the values without claiming a minimum number of records.

## 5. Minimum point records without a hidden truth table

The information model fixes the initial two-sided S1 evidence. Every unresolved point may be completed independently and one additional observation reveals one point's sign at unit cost. The objective is the shortest offline list determining the entire uniform-count curve. These costs exclude finding the list, constructing tables and checking proofs. Structural deductions from weights, aggregate certificates, extra priors or an approximate value at one budget would change the problem.

Suppose the submitted list leaves families $\mathcal K_{\star},\mathcal J_{\star}$ with common value vector $v$. To prove `min`, the checker can verify the following counterfactuals without reading any other true labels.

* For a newly proved failing support $t$, find some budget $b$ with $V_b(\mathcal J_{\star}\setminus\lbrace t\rbrace)\gt v_b$. For every compatible true completion, deleting $t$ leaves a subset of this obstacle family, so the optimum increases. Without a nonpositive witness one could make every member of $t$ positive. At least one such witness is necessary even if many failures exist.
* For a newly proved safe support $t$, find some $b$ with $V_b(\mathcal K_{\star}\cup\lbrace t\rbrace)\lt v_b$. Turning any unobserved member into a failure gives a superset of this obstacle family, so the optimum decreases. Every initially unresolved member of $t$ must be checked.

Supports have disjoint members. If each claimed support satisfies its inequality and the list uses just one negative record or all required positive records respectively, these lower bounds add up to the submitted cost. Failure to find such an inequality gives no proof that a shorter list exists.

For at most seven undecided supports, `exhaust` can instead consider three claims per support, namely no record, all positive, or one nonpositive. Skip claims incompatible with verified signs. For proposed failing and safe families $B'$ and $G'$ respectively, a cheaper compatible list satisfying

$$
\mathbf V(\mathcal K_0\cup B')=\mathbf V(\mathcal J_0\setminus G')=v
$$

would preclude this proof of minimality for every compatible completion. Any useful list reduces to these cases by dropping partial positive evidence and repeated negative witnesses. Independent completion realizes both endpoints, so equality is necessary as well as sufficient here. This is the [P2 argument](../phase3f1/RECOVERY.md). The 256 residual roots in the audit passed the first method.

## 6. Stronger distribution requirements and set containment

**Equal mass for supports of equal size (`sym`).** Require the uniform minimum and identical undominated acceptance vectors at both endpoints. If each particular support of size $j$ has total mass $a_j$, a rank $i$ has mass

$$
\sum_{j=1}^{\min(n,m)} a_j\binom{i-1}{j-1}.
$$

Its final symbol is fixed and the other $j-1$ come from earlier ranks. Thus the same feasible vectors give identical optimal values across this family, with uniform counting providing the lower bound on records. Equality of uniform values alone is insufficient.

**Every distribution (`all`).** Write $\operatorname{cl}(G)$ for the family of all unions of members of $G$, including the empty union. Require $\mathcal J_{\star}\subseteq\operatorname{cl}(\mathcal K_{\star})$. Each possibly failing support then has its last rank blocked by a known failing support in every order. Conversely, if some $t\in\mathcal J_{\star}$ lies outside the closure, the construction in Section 1 isolates its rank under $\mathcal K_{\star}$. No order can cover it under $\mathcal J_{\star}$. A point mass on a word with support $t$ distinguishes the optima at full budget. This proves the [all-distributions criterion](../phase3f1/MEASURES.md).

The closure's nonempty generators that cannot be written as unions of other members are necessary. They suffice by induction on support size. Once the closures agree, these generators can be computed from $\mathcal K_{\star}$ alone. Each generator missing from $\mathcal K_0$ needs one nonpositive witness. Every support in $\mathcal J_0$ outside the closure needs all its initially unresolved members verified positive. Omitting such evidence permits a completion changing the closure. All other records are unnecessary for this objective.

**Containment of named inputs (P1).** A separate optional check asks whether one feasible policy contains every feasible input set at the same budget. For $n\ge2$ with at least two cuts available or full budget, verify a pure failure for every rejected label and a mixed failure for each accepted label followed by a rejected one. Any additional word accepted by another order would have to reverse such a pair and end in the accepted label, contradicting the mixed failure. If a required failure truly does not exist, place the rejected label first and accept it alone, or place it before the accepted label in the first two slots and accept only the second. Missing evidence alone cannot establish that the failure does not exist. For $n=1$ only pure supports arise. The minimum number of negative types for P1 is separate from the P2 record count.

## 7. From residual blocks to a model

Why do roots with matching base bounds need no further point records, even for other distributions? For $n\ge2$ and $m\gt 1$, full-budget equality in Step 4 accepts every label outside $B_0$ at the bounding positions. Each such label can have at most its compatible members of $B_0$ before it. Equality in the sum of positions forces every label to have **all** those compatible predecessors.

If another order allowed by the outer evidence could accept a word missed by this policy, its last symbol would change from some rejected $t\in B_0$ to an accepted $a\notin B_0$. Initially $a$ precedes $t$, so they must be incompatible. In the new order $t$ precedes $a$, making the mixed failure end in the purportedly safe rank of $a$. This contradiction shows that every feasible set under the outer evidence lies inside the verified positive set. Its own policy therefore works under the inner evidence at its original budget, for any input masses.

For $n=1$ the inner set of safe labels is contained in the outer one, so equality of counts forces equality of the sets. For $m=1,n\gt 0$ a whole-block failure rules out the only rank even without a separate pure flag. For $n=0$ the single word is decided. Thus only residual blocks need supplemental records. If every block's curve is required and cross-block inference is excluded, their minimum counts add. Different starting thresholds or additional inference rules can change the minimum.

## Check one archived proof

From this directory in a Git checkout, use a trusted little-endian environment with Python 3.12, NumPy, a C++17 `g++` supporting 128-bit integers, GMP and MPFR headers and libraries. The checker compiles temporary libraries. Confirm the weight pin independently. The [portable instructions](USE.md) use an archive layout, whereas this command uses the [Git copy of model 62004](corpus/62004/).

```powershell
$pin = 'd06be41d144e1217ed95b9bc01a80a11afa584ba06b37913dd3836c494c40701'
python -I -B check.py corpus/62004/model.f32 corpus/62004/interval.bnd --expect $pin --require min --extension corpus/62004/min.x --root 0 13 2 --budget 2 --negative 0 12 --total 32
```

Require exit code 0 and `status=ACCEPT`. The initial `simultaneous_gap` is 157,216, while one point record proves `actual_gap=0`. The example root has optimum 864 at a cap of two cuts. Rival 12 defeats target 13 on $(13,13,0,12,0)$. With 32 cuts shared across the whole model the optimum is 1,055,009,626. A rejection, unsupported case, crash or timeout gives no certificate.

The [audit](AUDIT.en.md) covers 208 archived models. It establishes exact curves for the 96 length-four and 32 length-five models and bounds for the remaining 80 longer models. This argument is conditional on the stated arithmetic and checker assumptions. It gives no general claim about language-model reasoning, unseen models or runtime optimality.
