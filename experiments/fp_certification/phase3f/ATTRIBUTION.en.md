# Why correct predictions remain uncertified

[Project guide](../phase3f2/README.md) · [中文原文](ATTRIBUTION.md) · [Experiment](../phase3e2/analysis/PRIMARY.en.md) · [Proof](../phase3f2/PROOF.en.md) · [Verification audit](../phase3f2/AUDIT.en.md)

**Question.** Suppose a proof could consult an exact list of the model's mistakes and choose any order of the symbols. How many additional predictions could it certify while still accepting whole groups? On the 32 length-five models, the optimum is only **9,407 above the deployed count**, out of 104,627,614 correct predictions left uncertified.

**Evidence status.** This is a retrospective analysis of the [Phase 3E.2 cohort](../phase3e2/configs/PROSPECTIVE.md) at [`0f49314`](https://github.com/KiriSchrieffer/MathematicalFoundationsOfCertifiableLLMReasoning/tree/0f49314910b49ec66613df6f8909b7c10b49663b/experiments/fp_certification/phase3f). Complete references exist for 96 length-four and 32 length-five models. We first computed [bounds from weights](PILOT.md), then examined reference labels to diagnose the limits of the grouping rule. That diagnosis informed the later procedure for resolving uncertain cases. The procedure can run without reading a truth table. Its development used these same models.

## Which predictions can share a proof?

A one-layer, one-head transformer of width 32 reads a word of length $K$ over $\lbrace 0,\ldots,63\rbrace$. At the final position it scores all 64 possible answers. The task is to output the largest symbol $m$. A **strict win** means the score of $m$ exceeds each rival's score. Ties at the top involving $m$ count as failures. The [ordered FP32 graph](../PROOFS.md) fixes the learned binary32 weights, rounds products and sums separately to nearest with ties to even, sums in index order, retains subnormals and requires correctly rounded division, square root and exponential. There is no fused multiply-add. Scores must come from this finite computation with a positive attention denominator.

A block $r=(q,m,n)$ fixes the last symbol, the maximum, and the number of positions below the maximum among the first $K-1$ positions. The **support** $S$ is the set of distinct smaller symbols in that prefix. Choose one total order of the $m$ smaller symbols for the block. The group of a word is the rank of the last element of $S$ in that order. Accept or reject each entire rank. A block with $n=0$ is a singleton, handled separately.

A budget $b$ permits at most $b$ switches between adjacent accept/reject decisions in rank order. The first decision is free. Full budget allows every boundary, at most $m-1$ switches when $n\gt 0$. Orders can differ across blocks and budgets. For $n\gt 0$ and $D=\binom{K-1}{n}$, the block has $Dm^n$ words. Rank $i$ contains $D(i^n-(i-1)^n)$ words, by subtracting the words using only the first $i-1$ symbols from those using the first $i$.

### A hypothetical collision

Suppose $(1,2,3,3,3)$ is correct but $(1,1,3,3,3)$ and $(2,2,3,3,3)$ fail. All three are in block $(3,3,2)$ and have supports $\lbrace 1,2\rbrace$, $\lbrace 1\rbrace$ and $\lbrace 2\rbrace$. If 1 comes last among these two symbols, the first word shares a group with the second. If 2 comes last, it shares a group with the third. No safe rank can cover the first word.

### Union criterion

Let $\mathcal H$ be the family of supports of failing words in the **same block**. One failure suffices to include a support. For a correct word with nonempty support $S$, a collision with a failure occurs under every order if and only if

$$
S=\bigcup_{E\in\mathcal H, E\subseteq S} E .
$$

**Proof.** Suppose equality holds. In any order, the last element of $S$ belongs to some failing subset $E$ of $S$. That element is last in $E$ as well. Conversely, if equality fails, choose $a$ outside the union but in $S$. Put $S\setminus\lbrace a\rbrace$ first, then $a$, then the other symbols. A failure sharing the rank of $a$ would have support contained in $S$ and containing $a$. Our choice excluded every such support.

Hence at full budget or with at least two switches, exact labels permit individual coverage precisely when equality fails. Selecting that single safe rank costs at most two switches. One switch instead requires a safe prefix or suffix containing the word, and zero switches require the entire block to be safe. This statement concerns one word. It permits a different order for the next word. See the [earlier isolated-symbol argument](../phase3e2/distribution/review/README.md).

## Five counts and four differences

All counts below use full budget. Compute them block by block and sum them over model–input pairs. Each input has equal weight within a model. Models of one shape have equal domain sizes.

| Count | Permitted proof or reference |
|---|---|
| $L$ | Choose the best of natural, compatibility and reverse construction orders in each block under the fixed S1 test. A single order wins. |
| $I$ | Optimize over **all** orders, retaining S1. |
| $C$ | Optimize over all orders, allowing every rank containing only strict wins. One order must still serve the block. |
| $Z$ | Count the union of individually reachable words with exact labels. The order may now depend on the word. |
| $T$ | Count all strict wins, without a grouping restriction. |

[S1](../phase3e2/scale/THEORY.md) certifies a word when each directed integer lower bound on its scaled margin reaches 16 ticks on the $2^{-44}$ grid. A rank passes only when every member passes. The [soundness argument](../phase3f2/PROOF.en.md) makes this sufficient. Missing the threshold leaves correctness open. Candidate inclusion, soundness and the individual union then give $L\le I\le C\le Z\le T$. Subtraction yields

$$
T-L=(T-Z)+(Z-C)+(C-I)+(I-L).
$$

| Full-budget count | Length 4, 96 models | Length 5, 32 models |
|---|---:|---:|
| Domain | 1,610,612,736 | 34,359,738,368 |
| Strict wins $T$ | 1,609,480,349 | 34,329,498,966 |
| Individually reachable $Z$ | 1,608,254,451 | 34,224,897,204 |
| Best common order per block $C$ | 1,608,254,176 | 34,224,880,759 |
| Best order under S1 $I$ | 1,608,254,043 | 34,224,876,841 |
| Delivered $L$ | 1,608,253,829 | 34,224,871,352 |
| **Correct but uncertified** $T-L$ | **1,226,520** | **104,627,614** |
| Individually impossible $T-Z$ | 1,225,898 | 104,601,762 |
| Cost of one joint order $Z-C$ | 275 | 16,445 |
| Numerical test $C-I$ | 133 | 3,918 |
| Order search $I-L$ | 214 | 5,489 |
| **Maximum net gain** $C-L$ | **347** | **9,407** |
| Net gain in percentage points | 0.000021545 | 0.000027378 |

The [original length-five experiment](../phase3e2/results/confirm_v1/report/5-64.csv) raised coverage from 34,055,333,100 pairs (99.1141%) to 34,224,871,352 (99.6075%). The denominator is $32\cdot64^5$. Strict accuracy is 99.9120% on that same domain. There are 30,239,396 strict losses and six target ties. All 30,239,402 are outside the gap $T-L$.

The **104,601,762** individually impossible pairs are identifiable by the union criterion. The other three terms compare counts. Of the remaining 25,852 individually reachable misses, the joint constraint accounts for a difference of **16,445**. Thus $T-C=104{,}618{,}207$. Better search followed by exact labels permits **5,489 + 3,918 = 9,407** net additional pairs. A new order can drop previously covered words. The differences do not identify three disjoint lists of inputs or guarantee retention of the original accepted set.

| Fraction of correct misses | Length 4 | Length 5 |
|---|---:|---:|
| Individual obstruction, pooled $(T-Z)/(T-L)$ | 99.9493% | **99.9753%** |
| Total grouping loss, pooled $(T-C)/(T-L)$ | 99.9717% | **99.9910%** |
| Total grouping loss, mean of model fractions | 99.9296% | 99.9736% |
| Total grouping loss, minimum model fraction | 98.4987% | 99.8455% |

Pooled fractions divide the sums. A mean of fractions gives each model equal weight regardless of its number of misses. See [per-model optima](results/optimal/models.csv), [their summary](results/optimal/summary.json), [per-model reachability](results/attainable/models.csv) and [its summary](results/attainable/summary.json).

**Why other analyses give different numbers.** Holding the chosen order fixed at length five, accepting its remaining wholly correct ranks adds 694. Reoptimizing first gives the 3,918 numerical difference above. The attribution depends on the sequence of comparisons. The original [counterexample-based upper bound](results/bracket/models.csv) had full-budget width 65,786. It comprises 5,489 for search, 3,918 for S1, 31,958 for failures the reverse test could not exclude and 24,421 for relaxing rank positions. The last two inflate the bound. At length four the corresponding identity is $1{,}124=214+133+517+260$. This 517 is unrelated to the earlier historical cohort's residual count.

## Counting blocked supports

For a particular support of size $j$ there are $D$ choices of low positions and as many assignments to those positions as there are surjections onto the $j$ symbols. Inclusion–exclusion gives the multiplicity

$$
D\sum_{i=1}^j(-1)^{j-i}\binom ji i^n .
$$

Count each distinct nonempty union of failing supports of size at most $n$ once, using this multiplicity, then subtract the failing words themselves. Counting only correct words with the **same** support as a failure gives just 728,366 and 18,488,590 at lengths four and five. Several failing supports can obstruct a larger support together. Raising the switch limit from one to two expands the individual union by 345,960 and 9,614,192 respectively. A single certificate need not realize these gains.

For $s$ pairwise disjoint failing supports of sizes $\ell_i$, distinct subfamilies have distinct unions. The coefficients of degrees 1 through $n$ in $\prod_i(1+x^{\ell_i})$ count the possible blocked supports by size. If every edge has size $n$ with one failing word, the individually blocked correct count is $s(Dn!-1)$. Subtract $sDn!$ from the total rejected count in the [full-budget formula](GEOMETRY.md) to obtain the joint loss. In the directed matching construction with two free positions, $T-Z=s$ and $Z-C=2s^2-s$. In the 81-word example these are 2 and 6. A tree allowed to split each coordinate down to individual words can accept every correct word. This constructed example emphasizes joint conflict, whereas individual obstruction dominates in the trained length-five cohort.

## How the optimum was checked

For a block, let $P$ denote the true strict wins, $S^-$ the S1-certified words and $S^+$ the words left after a reverse bound certifies strict defeats. Thus $S^-\subseteq P\subseteq S^+$. For any set $A$, let $H(A)$ contain each support with a member outside $A$. Let $V_b(H)$ be the best count avoiding ranks hit by the forbidden family $H$. More forbidden supports can only restrict the feasible choices. Consequently

$$
V_b(H(S^-))\le V_b(H(P))\le V_b(H(S^+)).
$$

A single failing word makes the corresponding support forbidden. Removing a possible obstruction requires establishing that **all** its remaining members are correct. When the two bounds meet at every budget, any feasible order attaining the lower bound is optimal at that budget. Equality only at full budget generally does not suffice. There is a [special case](THEORY.md) when the lower bound attains the full-budget upper bound on rank positions. Then the position constraints also agree at smaller budgets. See [the stopping proof](EXACT.md).

| Stage | Length 4 | Length 5 |
|---|---:|---:|
| Singleton blocks, all resolved | 199,680 | 66,560 |
| Blocks with $n\gt 0$ | 405,216 | 201,600 |
| Resolved by position bounds | 405,150 | 201,410 |
| Blocks requiring optimization | 66 | 190 |
| Words checked by summing directional tables | 123,522 | 5,979,958 |
| Words still undecided by those sums | 67 | 748 |
| Blocks still having unequal endpoints | 46 | 76 |
| Distinct words evaluated on the scalar graph | 67 | 122 |
| Support types still undecided at stopping | 0 | 21 |
| Additional block–budget witnesses | 940 | 2,817 |

1. **Reference calculation.** From the stored nonpositive input IDs, build the true obstruction family. For the 256 residual blocks, solve the three optimization problems above, reusing identical families within a block. The [solver](pilot/quotient.py) groups interchangeable labels and searches over their counts. Of 397 distinct solves, 332 were cross-checked by working backward on named subsets and 65 via canonical representatives. The true-family state counts sum to 1,239,121 with maximum 98,304. See the [per-block records](results/optimal/roots.gz) and [calculation](pilot/optimal.py).
2. **Recovery without reading reference labels.** Reconstruct the same residual blocks from weights and verified bounds. Among [6,103,480 directional sums](results/supports/summary.json), 5,492,719 prove a win and 609,946 prove a loss, leaving 815 undecided words in 209 uncertain support types. In 122 blocks the endpoints still differ. Visit types by size and then lexicographically, checking their words in lexicographic order until a failure or exhaustion. Recompute the bounds and stop at equality for all budgets. [This run](results/refinement/summary.json) needed 189 scalar evaluations on 59 models, with 67 wins, 122 losses and no ties. The other 69 models needed none. The other 626 words needed no scalar evaluation. At stopping, 21 support types in 15 blocks remained undecided without affecting the answer.
3. **After releasing the references.** Two scalar evaluations agreed on the 189 signs. The [cross-check](results/refinement/crosscheck.json) verified every submitted order, acceptance pattern, switch count and optimum at 3,757 residual budget settings and matched all 128 decompositions. Increasing each submitted optimum by one led to rejection. For individual reachability, the [subset recurrence](pilot/attainable.cpp) was checked by trying possible last symbols on 270,336 distinct residual supports and using the greatest feasible set on blocks settled by position equality.
4. **Discovery cost and proof size.** With the initial directional evidence fixed, allow any unobserved signs to vary independently and charge one per revealed point. One of the 189 records was redundant. Of 187 necessary types, 122 bad types each require one negative witness and 65 good types together require 66 positive records. Thus [188 records suffice and are minimal](results/refinement/point_minimum.json) for all uniform counts under this interface. See [the sensitivity calculation](pilot/minimum.py) and [point-information lower bound](EXACT.md). The later [checker](../phase3f2/PROOF.en.md) verifies necessity without access to the hidden truth table.

These 6,103,480 words constitute about 0.01697% of the short domains. The fraction omits construction of projections and tables, candidate search, negative evidence, optimization, reconstruction and verification. Repeated arithmetic also costs time. Neither the count of words nor the minimum record count gives an end-to-end speedup.

## A guarantee across budgets differs from a full-budget gain

Let $L_r(b)$ be the certified count at budget $b$ for block $r$. To bound the improvement for **every** vector of block budgets, form $\sum_r\max_b(U_r(b)-L_r(b))$ for each model, divide by its domain size and multiply by 100. The maximizing budget can differ by block. The table reports means in percentage points and counts at or below 0.01 percentage points. The [proposed study](PROTOCOL.md) uses the first row for the initial guarantee. The last two rows diagnose it on previously seen weights.

| Quantity used for $U_r$ | Length 4 mean | Within limit | Length 5 mean | Within limit |
|---|---:|---:|---:|---:|
| Initial positional upper bound | 0.001288 | 92/96 | 0.001146 | 30/32 |
| Exact optimum on $S^+$ | 0.001267 | 92/96 | 0.001012 | 30/32 |
| Exact optimum on $P$ | 0.000229 | 95/96 | 0.000049 | 32/32 |

For length-five model 62004 the initial width is 157,216 and the true room for improvement is zero. For 62027 these counts are 131,132 and 18. At length four, 61027 still has a true worst gap of 2,744 (0.016356 percentage points). Later evaluation cannot retroactively make the initial guarantee tighter.

### Why two wide intervals have opposite explanations

Consider a block with $n\gt 0$ and just one possible failing support, of size $j$, with no confirmed failure. The optimistic endpoint accepts the entire block. If that support is forbidden, the [single-edge case](GEOMETRY.md) gives the loss

$$
\Delta_b=D\begin{cases}
m^n & b=0,\\
\min\lbrace m^n-(m-1)^n,j^n\rbrace & b=1,\\
j^n-(j-1)^n & b\ge 2.
\end{cases}
$$

With zero switches the only safe answer rejects the whole block. With one, put a member of the support last and reject that last rank, or reject the shortest leading segment containing all $j$ symbols. With two switches put those symbols first and reject only rank $j$. The obstruction cannot finish earlier and rank sizes never decrease. This compares the two support optima. The deployed heuristic can have a separate search gap.

- **62004.** For $(q,m,n)=(29,34,3)$, $D=4$. The zero-switch width is $4\cdot34^3=157{,}216$. On $(34,33,33,33,29)$ the target 34 loses to 35. Rejection at zero switches was necessary. No budget in this block admits an improvement.
- **61027.** For $(14,14,3)$, $D=1$. On $(13,13,13,14)$ the target 14 wins. The entire block of 2,744 words was safe. The zero-switch loss is real and the one-switch loss is one.

[Eight length-four and two length-five blocks](results/refinement/single.json) meet these conditions. They contribute 19,339 of 20,744 and 288,288 of 393,925 to the initial simultaneous widths (93.23% and 73.18%). Their true gains are only 3,176 and zero. The [formula check](pilot/single.py) also covered 16,338 small parameter–budget combinations. This observation was made after seeing the data.

## Recompute the counts

From the repository root in PowerShell, use Python 3.12 with assertions enabled. The following standard-library calculation joins the experiment, individual reachability, optimum and verifier records by seed. It checks each difference before pooling. For the original rank and reference counts per seed, see the [experiment replay](../phase3e2/analysis/PRIMARY.en.md#reproduce-the-length-five-totals).

```powershell
@'
from pathlib import Path
import csv, json

base = Path("experiments/fp_certification")
def rows(path):
    with (base / path).open(encoding="utf-8", newline="") as f:
        data = list(csv.DictReader(f))
    index = {int(r["seed"]): r for r in data}
    assert len(data) == len(index)
    return index

measured = rows("phase3e2/results/confirm_v1/report/5-64.csv")
optimal = rows("phase3f/results/optimal/models.csv")
access = rows("phase3f/results/attainable/models.csv")
audit = json.loads((base / "phase3f2/study/supplements.json").read_bytes())
checked = {r["seed"]: r for r in audit}
assert set(measured) == set(range(62001, 62033))
totals = []
for seed, a in measured.items():
    b, c, d = optimal[seed], access[seed], checked[seed]
    assert a["weights"] == b["weights"] == c["weights"]
    N, A, L, T = (int(a[k]) for k in ("domain", "natural_full", "adaptive_full", "strict"))
    I, C = int(b["inner_optimum"]), int(b["semantic_optimum"])
    Z = int(c["individually_attainable"])
    assert N == 64**5 and A <= L <= I <= C <= Z <= T <= N
    assert L == int(b["delivered"]) == d["lo"][-1]
    assert C == d["extensions"]["min"]["totals"][-1][-1]
    assert T == int(b["strict"]) == int(c["strict"])
    parts = T-Z, Z-C, C-I, I-L
    assert parts == tuple(int(b[k]) for k in ("individual", "joint", "numerical", "solver"))
    totals.append((N, A, L, I, C, Z, T, *parts))
N, A, L, I, C, Z, T, *parts = map(sum, zip(*totals))
print(N, A, L, I, C, Z, T)
print(parts, sum(parts), C-L)
print([round(100*x/N, 6) for x in (A, L, T)])
print([round(100*x/(T-L), 3) for x in (T-Z, T-C)])
'@ | python -B -
```

The lines show the seven totals, the four differences with the gap and maximum net gain, three percentages of all inputs, and two percentages of correct misses.

```text
34359738368 34055333100 34224871352 34224876841 34224880759 34224897204 34329498966
[104601762, 16445, 3918, 5489] 104627614 9407
[99.114064, 99.607485, 99.911992]
[99.975, 99.991]
```

To check stored witnesses and then **recompute** the two analyses from archived data, run these commands in order from the root. Only the first uses the standard library alone. The others use the [full replay environment](REPLAY.md), including the earlier experiment packages, NumPy, psutil, MinGW-w64 g++ and GMP. Use a complete checkout. The commands compare against existing records without saving new results.

```powershell
python -B -m experiments.fp_certification.phase3f.integrity --review
python -B -m experiments.fp_certification.phase3f.pilot.attainable
python -B -m experiments.fp_certification.phase3f.pilot.optimal
```

For the original whole-directory inventory, use `--check` instead of `--review` on a clean checkout of the pinned research commit. The [manifest](MANIFEST.json) predates this English page.

## Scope

The small residual cost depends on the observed weights, 64 symbols and at most four lower prefix positions. Both the number of unresolved words and the dynamic program's state space can grow sharply. The first recovery procedures shared parts of the arithmetic and combinatorial code. The [subsequent FC2.1 audit in the same snapshot](../phase3f2/AUDIT.en.md) used a separate checker and explicit evidence format. That audit does not measure performance on new weights, establish a general cost bound or rule out a different proof system that splits ranks.
