# Limits of groupwise transformer certification

[One-minute overview](../../../README.md) · [Research snapshot](https://github.com/KiriSchrieffer/MathematicalFoundationsOfCertifiableLLMReasoning/tree/0f49314910b49ec66613df6f8909b7c10b49663b/experiments/fp_certification/phase3f2) · [中文研究入口](../README.md)

A proof can certify thousands of predictions at once if it can show that the model is correct on every input in a group. A single failure rules out the entire group. **How much coverage could we gain by choosing the groups more carefully, even with perfect knowledge of the model's answers?**

This project builds on [Gross et al., *Compact Proofs of Model Performance via Mechanistic Interpretability* (NeurIPS 2024)](https://proceedings.nips.cc/paper_files/paper/2024/hash/90e73f3cf1a6c84c723a2e8b7fb2b2c1-Abstract-Conference.html). It studies one family of proofs for the maximum-of-a-sequence task. The experiments concern small trained transformers and a specified arithmetic graph.

| Start here | What to look for | 中文原文 · `0f49314` |
|---|---|---|
| [Experiment](../phase3e2/analysis/PRIMARY.en.md) | The coverage comparison specified before training, its denominator and costs | [实验](https://github.com/KiriSchrieffer/MathematicalFoundationsOfCertifiableLLMReasoning/blob/0f49314910b49ec66613df6f8909b7c10b49663b/experiments/fp_certification/phase3e2/analysis/PRIMARY.md) |
| [Proof](PROOF.en.md) | The collision criterion and why feasible orders and counterexamples bound the optimum | [证明](https://github.com/KiriSchrieffer/MathematicalFoundationsOfCertifiableLLMReasoning/blob/0f49314910b49ec66613df6f8909b7c10b49663b/experiments/fp_certification/phase3f2/PROOF.md) |
| [Gap analysis](../phase3f/ATTRIBUTION.en.md) | Retrospective attribution, with a short calculation from the per-model files | [归因](https://github.com/KiriSchrieffer/MathematicalFoundationsOfCertifiableLLMReasoning/blob/0f49314910b49ec66613df6f8909b7c10b49663b/experiments/fp_certification/phase3f/ATTRIBUTION.md) |
| [Verification audit](AUDIT.en.md) | Independent program checks on the same models, stress tests and trust assumptions | [审计](https://github.com/KiriSchrieffer/MathematicalFoundationsOfCertifiableLLMReasoning/blob/0f49314910b49ec66613df6f8909b7c10b49663b/experiments/fp_certification/phase3f2/AUDIT.md) |

## A correct prediction that no order can isolate

Suppose the maximum symbol strictly outscores its rivals on $(1,2,3,3,3)$ but fails to do so on $(1,1,3,3,3)$ and $(2,2,3,3,3)$. This is a hypothetical example. All three words end in 3, have maximum 3, and have two entries below 3 among their first four positions. They therefore belong to the same **block**.

For each word, collect the distinct symbols below the maximum in its prefix. These **supports** are $\lbrace 1,2\rbrace$, $\lbrace 1\rbrace$ and $\lbrace 2\rbrace$. Order the smaller symbols once for the whole block. Group words by the last member of their support in this order. If 1 comes after 2, the correct word shares a group with the second word. If 2 comes after 1, it shares a group with the third. Either way, accepting its whole group would certify a failure.

**Union criterion.** Fix a block. Let $\mathcal F$ consist of supports realized by at least one failure in that block. For a correct word with nonempty support $S$, every order forces a collision with a failure exactly when

$$
S=\bigcup_{E\in\mathcal F, E\subseteq S} E .
$$

**Proof.** If equality holds, the last member of $S$ belongs to a failing subset of $S$. It is last in that subset too. Conversely, if equality fails, choose an element of $S$ absent from every such subset. Put all other members of $S$ first, then this element, then all outside symbols. A failure in its group would have support contained in $S$ and contain the chosen element, a contradiction.

This characterizes one word at a time with exact labels and the freedom to pick any order. Selecting just that rank needs at most two switches. One switch can be too few. Several individually reachable words can require incompatible orders. A sound numerical test can also leave a wholly correct group undecided.

## What the experiment fixes

- **Model and arithmetic.** One attention layer has one head. The final position forms a weighted sum of value vectors, applies an output projection and adds a residual before scoring each possible symbol. Width is 32. The [specified forward pass](../PROOFS.md) rounds individual products and additions to binary32, accumulates left to right, uses nearest-even rounding and gradual underflow, and forbids fused multiply-add. Square root, division and exponential must be correctly rounded. The graph requires finite intermediates and a positive denominator. A strict win requires the maximum symbol's score to exceed every other score. A tie for the lead fails.
- **Groups.** The key $(q,m,n)$ records the final symbol, maximum and number of prefix positions below the maximum. Rank the symbols $0,\ldots,m-1$. Each rank is accepted or rejected as a whole. An empty support gives a singleton block, handled separately.
- **Budget.** Count changes between adjacent bits in the ordered accept/reject sequence. Full budget allows all $m-1$ boundaries for a nonempty support. A new order is allowed per block and per budget. This limit counts switches. Runtime, storage and the work of searching for an order are measured separately.
- **Three candidates.** At full budget, choose the largest certified count per block among natural order, a compatibility-based order and an order built from the end by removing symbols. All three use the same sufficient numerical test (S1). Only one order is used in each block. Taking the union of their accepted inputs would change the rules.

## What the counts measure

For the [32 length-five models](../phase3e2/results/confirm_v1/report/5-64.csv), the denominator is $32\cdot64^5=34{,}359{,}738{,}368$ equally weighted model–input pairs. Coverage counts certified pairs. Strict accuracy counts strict wins, including those left uncertified.

| Quantity | Pairs | Fraction of all pairs |
|---|---:|---:|
| Certified under the natural order | 34,055,333,100 | 99.1141% |
| Certified by choosing one of three orders per block | 34,224,871,352 | 99.6075% |
| Strictly correct under exhaustive evaluation | 34,329,498,966 | 99.9120% |

The difference between the last two counts is **104,627,614**. To explain it, first expand the order search, then replace S1 with exact labels, then relax joint coverage. Each row measures a difference in counts at full budget.

| Change in what the proof may do | Increase in count |
|---|---:|
| Search all orders with S1 fixed | 5,489 |
| Use exact correctness labels with orders optimized again | 3,918 |
| Allow different orders for different individual words | 16,445 |
| Drop grouping and count all remaining correct words | 104,601,762 |

The union criterion accounts for **99.975%** of the gap. Including the loss from needing one common order gives **104,618,207 pairs (99.991%)**. Within these rules the best possible **net** gain is **9,407**. An optimal order may give up some earlier coverage. See the [per-model decomposition](../phase3f/results/optimal/models.csv) and [individual reachability counts](../phase3f/results/attainable/models.csv).

## Which results were known at the snapshot?

The five research links refer to [`0f49314910b49ec66613df6f8909b7c10b49663b`](https://github.com/KiriSchrieffer/MathematicalFoundationsOfCertifiableLLMReasoning/commit/0f49314910b49ec66613df6f8909b7c10b49663b). The English guides were added afterward. All three stages below were already present there.

1. **Before training**, the [local protocol](../phase3e2/configs/PROSPECTIVE.md) specified the length-five comparison and two timing questions. The coverage gain was 0.493421 percentage points. The models are the statistical units.
2. **After examining those models**, the [gap analysis](../phase3f/ATTRIBUTION.en.md) calculated what could be achieved over all orders. This analysis reused the training cohort.
3. **In a retrospective audit**, a separate checker rebuilt bounds from the weights of 208 models. For all 96 length-four and 32 length-five models, it verified matching bounds and feasible orders at every switch budget. The other 80 models have bounds only. Independence here concerns the programs and execution paths. Both implementations depend on a common specification, trusted weights, compilers, arithmetic libraries and runtime. See the [trust boundary](TRUST.md) and [audit](AUDIT.en.md).

**Open questions.** Could a few projections of the hidden state prove a positive margin for a group without evaluating each word? Could such a certificate justify each update to a running maximum? Neither is established here. The [proposed new cohort](../phase3f/PROTOCOL.md) is a study design. No success rate on unseen models follows from the audit.

## Reproduce a check

**From the repository root**, use Python 3.11+ for the saved counts and ordering witnesses. The [gap analysis](../phase3f/ATTRIBUTION.en.md#recompute-the-counts) also provides a direct CSV calculation.

```powershell
python -B -m experiments.fp_certification.phase3f.integrity --review
python -B -m experiments.fp_certification.phase3f2.study.seal
```

Expect 128 short models, 3,757 residual block–budget witnesses and a manifest digest beginning `036144988fd7`. The first command checks the stored analysis. The second checks the bindings of 928 archived files. For whole-directory inventories in phases 3E.2 and 3F, use a clean checkout of the research snapshot. They detect additional files, including translations. For Phase 3E.2, use the [public verifier](../../../publication/verify_phase3e2.py), which accounts for the [17 redacted records](../../../publication/phase3e2-redactions.csv).

**To verify a certificate from the weights**, use the recorded Windows x64 environment with Python 3.12, NumPy 1.26, MinGW-w64 g++ 13.2 (C++17 with 128-bit integers), GMP and MPFR headers and libraries. The checker builds temporary native code. Use trusted sources and a trusted compiler. Check the [weight identity](study/models.json) independently of any packet submitted for verification.

```powershell
cd experiments/fp_certification/phase3f2
$pin = 'd06be41d144e1217ed95b9bc01a80a11afa584ba06b37913dd3836c494c40701'
python -I -B check.py corpus/62004/model.f32 corpus/62004/interval.bnd --expect $pin --require min --extension corpus/62004/min.x --root 0 13 2 --budget 2 --negative 0 12 --total 32
```

Expect exit code 0 and `status=ACCEPT`. For model 62004 the initial simultaneous gap bound is 157,216. One extra point proves the actual gap is zero. The requested block has optimum 864 at two switches. A separate query with 32 switches **shared across the model** returns 1,055,009,626.

The checkout stores this model under [`corpus/62004/`](corpus/62004/). The [portable archive](FC2-checker.zip) uses `examples/62004/` as in [its instructions](USE.md). For repository replay use [the replay module](study/replay.py). The snapshot's Chinese audit points to a `REPLAY.md` that is absent in this directory. The [English audit](AUDIT.en.md) gives the exact commands and explains what each one checks.
