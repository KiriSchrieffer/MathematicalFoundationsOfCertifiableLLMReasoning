# Verification audit of groupwise Max-of-K certificates

[中文原文](AUDIT.md) · [Project](README.md) · [Experiment](../phase3e2/analysis/PRIMARY.en.md) · [Gap analysis](../phase3f/ATTRIBUTION.en.md) · [Soundness proof](PROOF.en.md)

**What was verified?** A second program checked bounds for all 208 previously trained models. For **96 length-four and 32 length-five models**, it also established the exact maximum coverage at every switch budget, with a feasible order and acceptance pattern attaining each value. For the other 80 models the result is an interval. The checks found no false acceptance, unsupported exclusion, false optimum or false minimum in the submitted evidence.

This is the retrospective FC2.1 audit at `0f49314910b49ec66613df6f8909b7c10b49663b`. The [original experiment](../phase3e2/configs/PROSPECTIVE.md) fixed its comparisons before training. The subsequent attribution and this audit used models the researchers had already seen. Independence here means separate implementations and fresh processes within the same project. There was no new training, blind sample, formal verification of the entire software stack or external peer review of this audit.

## What counts as a certificate

Each model has one transformer layer, one attention head and width 32. From a sequence of $K$ symbols drawn from $0,\ldots,V-1$, the final position predicts the largest symbol $m$. A word is **strictly correct** if the output score for $m$ exceeds every rival score under the prescribed binary32 evaluation. A tie for first is nonpositive.

A block (called a *root* in the files) fixes the final symbol $q$, the maximum $m$ and the number $n$ of prefix positions below $m$. A word's *support* is the set of distinct lower symbols in its prefix. For $n\gt 0$, order the $m$ possible lower symbols and group words by the last-ranked member of their support. Each rank is accepted or rejected as a whole. For $n=0$ the block is a singleton. Each switch between adjacent rank decisions costs one cut. An order can be chosen separately for each block and budget. Full budget permits every switch, up to $m-1$ when $n\gt 0$.

For block $r$ at budget $b$, $L_r(b)$ is a verified feasible count, $C_r(b)$ is the maximum count under exact correctness labels and $U_r(b)$ is an upper bound from verified counterexamples. For every vector of block budgets, the [bound proved for the base certificate](PROOF.en.md) gives

$$
L_r(b)\le C_r(b)\le U_r(b), \qquad
\sum_r\bigl(U_r(b_r)-L_r(b_r)\bigr)\le H,
$$

$$
H=\sum_r\max_b\bigl(U_r(b)-L_r(b)\bigr).
$$

The checker reports $H$ as `simultaneous_gap`. Replacing $U_r$ by $C_r$ gives `actual_gap` after exact recovery. The maximum is taken *before* summing. A common cap on every block, a shared total number of cuts and full budget answer different questions. All counts include position multiplicities. Coverage divides certified counts by $V^K$. Accuracy divides the number of strictly correct words by the same denominator. A rejected group may contain correct words.

## How the audit separated generation, checking and comparison

1. [Extraction](study/stage.py) copied the seven original weight matrices into [208 model files](study/models.json). A separate [adapter](pack.py) reproduced the bytes.
2. The [issuer](issuer/base.py) regenerated candidate orders (natural, compatibility-based and backward removal), positive flags and counterexample claims from the weights. It had no historical orders, failures or upper bounds as inputs. It saved the [base certificates and receipts](study/issue.json) and exited.
3. The [checker](check.py) reread the weight bits and evidence in a new process. It verified the supplied orders and their claims, without assuming that a particular heuristic had produced them. Its [recomputed receipts](study/check.json) matched for every model.
4. On the short domains, the [issuer](issuer/refine.py) reproduced the sealed base certificate, then refined only blocks with a gap at some budget. A second check recomputed the base and verified each of four supplements separately. Compare the [issuer receipts](study/refine.json) and [checker receipts](study/supplements.json).
5. The [seal](study/seal.py) checked both sets of receipts, the complete file list and the bytes of all 928 files (106,105,475 bytes). The SHA-256 of [the manifest](study/submission.json) is `036144988fd78875a1e8cc5207337d27252b18e8a060c22b5dd8a7b03d682272`.
6. Only after verifying that seal did the [reference comparison](study/reference.py) open the old curves and archived nonpositive input IDs. The [comparison report](study/reference.json) records this check. The historical labels were unavailable to the checker at run time, although researchers had seen them while designing the method.

## Base bounds across all budgets

A block remains open if its lower and upper counts differ at any budget. For each model the width below is $100H/V^K$ in percentage points (pp). The threshold column counts models whose initial width was at most 0.01 pp.

| Length, vocabulary | Models | Open blocks with $n\gt 0$ | Open singletons | Within 0.01 pp | Mean width (pp) | Maximum (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 4, 64 | 96 | 66 | 0 | 92/96 | 0.001288 | 0.043023 |
| 5, 64 | 32 | 190 | 0 | 30/32 | 0.001146 | 0.014642 |
| 10, 64 | 32 | 5,505 | 0 | 28/32 | 0.008439 | 0.125135 |
| 20, 64 | 32 | 20,984 | 60 | 19/32 | 0.028968 | 0.472874 |
| 10, 128 | 16 | 13,521 | 1 | 13/16 | 0.005352 | 0.022171 |

The [base records](study/check.json) cover 3,930,704 blocks, including 531,456 singletons and 3,399,248 blocks with lower symbols. Three orders give 563,500,032 rank decision bits. The records contain 4,247,358 budget breakpoints, 1,475,390 block-level counterexample flags, 33,063,166 one-symbol obstructions and 51,511,866 two-symbol obstructions. A single failure can support several claims. Adding those counts would overcount distinct failures.

All lower and upper curves and simultaneous widths matched the [earlier reconstruction](../phase3f1/data/bridge.json). On the two short domains, the comparison found **zero accepted words among 31,371,789 nonpositive inputs**, including six ties for first. Every one of the 523,248 one- or two-symbol obstruction claims had a strict loss even after excluding ties. Longer domains lack exhaustive reference labels.

The [witness reconstruction](study/probes.py) selected the first available example of each kind per model and used a dynamic program tracking required symbol occurrences to recover a word and a rival. Integer and MPFR-assisted evaluation agreed on the score difference for [831 obligations](study/probes.json) covering 208 singletons, 208 general blocks, 208 one-symbol supports and 207 two-symbol supports. Model 61068 had no two-symbol claim. These are counts of obligations, and words can repeat.

## Exact recovery and minimum extra evidence

The base numerical test (S1) computes integer lower bounds on positively scaled score differences, in units of $2^{-44}$. A forward sum of at least 16 ticks against every rival proves strict correctness. A separately computed reverse sum of at least 16 for one rival proves a strict loss. An inconclusive test leaves the label open.

A support is *bad* if any word with that support in the block is nonpositive. On open blocks, [the checker](rankcheck/extensions.py) recomputes local sums. It bounds the optimum by treating all unresolved supports as bad at one extreme and all as good at the other. It checks each extra point against the weights. One nonpositive word establishes a bad support, while a positive claim must cover every unresolved member. Exact recovery requires matching optima at every budget and legal orders with the stated costs. Equality at full budget alone can miss a difference at one cut.

| Quantity | Length 4 | Length 5 | Total |
|---|---:|---:|---:|
| Models with exact curves | 96 | 32 | 128 |
| Blocks refined | 66 | 190 | 256 |
| Words in those blocks | 123,522 | 5,979,958 | 6,103,480 |
| Budget witnesses per supplement mode | 940 | 2,817 | 3,757 |
| `trace` discovery records | 67 | 122 | 189 |
| `min` records for uniform counts | 67 | 121 | 188 |
| `sym` records for equal mass on equal-size supports | 67 | 121 | 188 |
| `all` records for every distribution | 67 | 131 | 198 |
| Initial upper bound on full-budget gain | 1,124 | 65,786 | 66,910 |
| Exact full-budget net gain | 347 | 9,407 | 9,754 |

For length five, the exact optimum exceeds the best-of-three policy by **9,407** model–input pairs. The [gap analysis](../phase3f/ATTRIBUTION.en.md) attributes 5,489 to searching all orders under S1 and a further 3,918 to replacing S1 by exact labels. Changing the order can lose old coverage. The net gain gives no guarantee that a particular set of extra words can be added while retaining every original word.

Of the 128 models, 56 needed no refinement, 72 had open blocks and 59 needed extra scalar evaluations. All 3,757 residual budget values agreed with the old reference. The four files per model address the same models and curves.

- **Information available.** Fix the initial positive and negative evidence. Unresolved points can be completed independently. Each further query reveals one word's label at unit cost. The minimum refers to the length of a sufficient offline record under this rule. It excludes building the tables, scanning the 6,103,480 words, finding the records, optimizing orders and checking the proof.
- **Discovery and necessity.** `trace` verifies the discovery order and stopping time. `min` establishes the shortest list for uniform counts using 188 points across 187 support types (122 strict losses and 66 wins). A type may require multiple positive points. For each necessary type, the verifier recomputes the opposite extreme and checks that at least one budget changes. A shared cache used 198 distinct point queries to generate all four files. Each file was checked independently.
- **Changing the measure.** `sym` covers distributions that give equal total mass to supports of equal size within a block. `all` uses the union closure of confirmed bad supports to determine the optimum for every input distribution. The numerical curves printed by the checker remain uniform counts. The four modes leave 21, 22, 22 and 13 types undecided, respectively, without affecting their claims. See the [measure argument](../phase3f1/MEASURES.md).
- **Withholding records.** [Removing](study/point_attack.py) each of 188 uniform records in turn separated the two possible values at some budget. Each of 198 removals for arbitrary distributions produced a separating support and candidate last symbol. The [386 witnesses](study/point_attack.json) show that individual records matter. Global minimality also requires the separate lower bounds in the [proof](PROOF.en.md).
- **Keeping the original threshold.** Replacing initial upper bounds by recovered exact values puts 95/96 and 32/32 models within 0.01 pp. The base certificates alone guarantee 92/96 and 30/32. For [model 62004](corpus/62004/), one extra point reduces the possible improvement from 157,216 to zero. The original threshold decision stays unchanged.

## Attempts to falsify the certificates

The [targeted tests](study/attacks.py) produced [157 rejections and 6 out-of-scope stops](study/attacks.json) in 163 cases. No invalid claim was accepted. Crashes, timeouts and internal errors would invalidate a test.

| Cases | What changed |
|---:|---|
| 12 | Weight bits, signed zero, shapes, excessive magnitude, NaN, infinity or a mismatched proof rebound to new weights |
| 22 | Truncated, concatenated, oversized or noncanonical files, trailing data, invalid JSON types, depth or integers |
| 24 | Evaluation graph, rounding, 15/16 threshold, 31-tick shift, decompression size, missing blocks or fabricated totals |
| 26 | Peak scores, permutations, padding, positive bits, counterexamples or intermediate and saturated budgets |
| 57 | Early or late stopping, missing points, rival scores, exchange classes, unpaid cuts or invalid lower bounds |
| 12 | Matching orientation, shared endpoints, block scope, axis splits, budget parity or threshold |
| 3 | Stronger distribution claim for 62014, false minimum for 62017 and missing positive point for 62027 |
| 7 | State, work and allocation limits, a one-cut discrepancy despite equal full-budget counts, and confusion between measures |

[Single-bit tests](study/bit_sweep.json) altered every bit of the expanded query blocks of two small controls, 4,072 plus 4,000 cases. Each mutation was recompressed and sealed again. All 8,072 failed structural, accounting or semantic checks independently of the trailing digest.

Positive controls passed with weaker valid bounds on five models, alternative valid permutations and exchange classes, different compression and a different minimality argument. Seven records for 62017 passed as sufficient. A cheaper compatible list disproved the claim that seven were necessary, even after recalculating costs and digests.

### Small domains and structural checks

- [Five control models](study/controls.json) permitted direct enumeration of words, permutations and decision patterns. They covered ties, margins of order $2^{-60}$, directed matchings, zero cuts, saturation and a point limit that allowed only base evidence. [Budget tests](study/budget_tests.json) checked 780 block-level reconstructions, 434 shared-budget enclosures and 30 exact allocations.
- [Matching tests](study/templates.json) covered 961 parameter choices in one designated block per model. The checker reconstructed both S1 directions on 1,887,249 words, verified 10,416 directed obstructions and matched 21,793 budget values. At one cut, rank grouping won 450 times, coordinate splits won 496 times and 15 tied. The [comparison](../phase3f1/T3.md) charges each internal node of a coordinate tree as one split.
- [Finite checks](study/laws.json) compared 70,342 budget values on 17,650 support systems with exhaustive enumeration, including the union criterion. They tested 802 [positive-budget inequalities](../phase3f1/T2.md), 245,475 [extra-cut bounds and 31 exact moduli](../phase3f/STABILITY.md), plus 11,904 even-budget identities. These are finite checks of the structural theory.
- The original runs exposed a shared range limit for peak scores and weights, missing trailing binary zeros for integer controls and a mutation that accidentally left a byte unchanged. The implementation separated the limits, supplied the grid padding and required actual byte changes. Temporary files from concurrent replay also triggered an integrity failure during packaging. After moving temporary work outside the archive, all 928 artifacts matched. None of these incidents admitted a false certificate.

## Trusted assumptions and failure handling

- **Identity and scope.** The caller supplies a trusted weight digest for the original seven little-endian binary32 matrices. A digest binds bytes but cannot establish their provenance. The [format](FORMAT.md) and [rules](rankcheck/rules.py) restrict shapes, finite weight magnitude to at most 8 and supported integer widths. Exact supplements require $K\le5$ and $V\le64$.
- **Arithmetic.** The [ordered evaluation](../phase3f1/FP.md) uses round-to-nearest with ties to even, gradual underflow, separate multiplication and addition, fixed left-to-right reductions, and correctly rounded division, square root and exponential. The compiler must respect the specified order and disable fast math and fused operations. Range, shift and rounding checks must succeed.
- **Software.** Trust the checker source, including its [parser](rankcheck/io.py), [native arithmetic](rankcheck/native.py), [scalar evaluation](rankcheck/scalar.py) and [optimization](rankcheck/logic.py), plus Python, NumPy, the C++ compiler, GMP, MPFR, operating system and hardware. The issuer uses exchange-class counts. The checker keeps the symbol labels and independently solves by deleting the last symbol. Both share the specification and constants, so a common specification error remains possible.
- **Isolation and limits.** [Workers](study/worker.py) monitor ordinary Python file reads. Compiler reads lie outside this mechanism. The 1,800 s and 4 GiB checks were retrospective process measurements. The [trust contract](TRUST.md) gives parsing and work limits. Only exit code 0 with `ACCEPT` verifies the requested strength. Rejection, unsupported size or cost, errors and interrupted runs confer no certificate. A weaker claim needs its own check.

These guarantees concern fixed weights under this evaluation order and grouping rule. They provide no guarantee for a different GPU kernel, a new population of models or language reasoning.

## Reproduce the checks

The [tested environment](USE.md) was Windows x64, Python 3.12.10, NumPy 1.26.4, MinGW-w64 g++ 13.2.0 with C++17 and 128-bit integers, GMP and MPFR 4.2.1 with headers and libraries. The checker compiles temporary libraries from trusted local code. Run from the repository root with a trusted toolchain on the search path.

```sh
python -B -m experiments.fp_certification.phase3f2.study.seal
python -B -m experiments.fp_certification.phase3f2.study.replay --part archive
```

The first command needs only Python and the archived files. It checks the receipts and hashes and prints the manifest digest above. The second also needs NumPy and the earlier archives. It compares against historical references and should end with `matched: archive`. Neither command issues new proofs. To rerun the independent checker on the entire [corpus](corpus/), run `python -B -m experiments.fp_certification.phase3f2.study.batch check --workers 4` for the 208 base packets and `python -B -m experiments.fp_certification.phase3f2.study.batch supplements --workers 4` for all four strengths on the 128 short models. These Windows runs compare the recomputed receipts with those on file. The [replay driver](study/replay.py) lists the other stages. To verify a certificate directly without the reference archive, run the following command from `experiments/fp_certification/phase3f2/`.

```sh
python -I -B check.py corpus/62004/model.f32 corpus/62004/interval.bnd --expect d06be41d144e1217ed95b9bc01a80a11afa584ba06b37913dd3836c494c40701 --require min --extension corpus/62004/min.x --root 0 13 2 --budget 2 --negative 0 12 --total 32
```

Expect `ACCEPT`, `simultaneous_gap=157216`, `actual_gap=0` and `minimum_points=1`. The specified block attains 864 words with at most two cuts. Rival 12 beats target 13 on $(13,13,0,12,0)$. The **separate** shared budget of 32 cuts gives 1,055,009,626 words across the model. The [portable package](FC2-checker.zip) places these files under `examples/62004/` inside its extracted checker directory. Compare [portable results](study/portable.json).

## Recorded costs

| Stage | Models | Batch wall time (s) | Longest model (s) | Peak working set (MiB) |
|---|---:|---:|---:|---:|
| [Generate base evidence](study/issue_resources.json) | 208 | 389.33 | 49.19 | 494.71 |
| [Verify base evidence](study/check_resources.json) | 208 | 160.92 | 21.12 | 645.52 |
| [Regenerate base and issue four supplements](study/refine_resources.json) | 128 | 121.49 | 55.20 | 107.10 |
| [Check base and four supplements](study/supplements_resources.json) | 128 | 66.80 | 15.67 | 88.25 |

**Rounding note.** The [Chinese audit](AUDIT.md) reports 15.68 s in the last row. The [recorded maximum](study/supplements_resources.json) is 15.673576399996819 s for model 62020, which rounds to 15.67 s.

These Windows runs used four workers pinned to individual cores. Batch time includes setup, per-model time excludes startup compilation and memory is the process high-water mark. Some stress tests ran concurrently and additional limits were introduced later. The stages perform different work, so timing ratios cannot establish a speedup.

The [manifest](study/submission.json) records 7,294,208 bytes of weights and 96,919,784 bytes of base evidence, including 17,552,515 for the short models. Supplements in `trace`, `min`, `sym` and `all` modes use 507,734, 465,704, 465,704 and 452,341 bytes respectively. A record with fewer points can take more bytes because it must also carry the minimality proof. Maximum residual volume per model was 1,885,137 words. The largest cumulative generation charge was 3,360,640 states. Bytes, scalar evaluations, state counts and elapsed time measure separate costs.
