# How much does symbol ranking change certification coverage?

[中文原文](PRIMARY.md) · [Project guide](../../phase3f2/README.md) · [Proof](../../phase3f2/PROOF.en.md) · [Gap analysis](../../phase3f/ATTRIBUTION.en.md) · [Verification audit](../../phase3f2/AUDIT.en.md)

**Phase 3E.2, prospective experiment.** On 32 models trained to return the largest of five symbols, changing how the proof groups inputs raised certified coverage from **99.1141% to 99.6075%**. The models, the numerical test and the maximum number of groups stayed fixed. The models were strictly correct on **99.9120%** of inputs. A proof can miss a correct prediction because the same group contains a failure.

The [protocol](../configs/PROSPECTIVE.md) and [local lock](../configs/PROSPECTIVE.lock.json) record the design frozen on 22 December 2026 UTC, before training. This was a local commitment without external registration. The [model tables](../results/confirm_v1/report/), [statistics](../results/confirm_v1/report/summary.json) and [interactive comparison](../atlas.html) report the 208 first attempts. All succeeded, with no replacements or missing proofs, replays or scheduled timings. The two earlier length-four cohorts of 151 and 32 models served as development data. Further cohorts on information, numerical methods, robustness and suffixes are separate.

## The experiment

The starting point is the Max-of-K task studied by [Gross et al. (NeurIPS 2024)](https://proceedings.nips.cc/paper_files/paper/2024/hash/90e73f3cf1a6c84c723a2e8b7fb2b2c1-Abstract-Conference.html). Here the question is how the proof's choice of groups affects what it can certify under a fixed floating-point evaluation.

Each width-32 transformer has one attention layer and one head. The final position queries all positions. Its attention output is added to its input representation, then a linear map gives one score per symbol. The model has no biases, normalization or feed-forward block. Each model took 3,000 AdamW updates using batches of 128 sequences sampled with replacement. Training and test streams were separate. The same training procedure was adapted to each input length $K$ and vocabulary size $V$.

The certificate concerns the seven learned matrices evaluated under [graph F](../../PROOFS.md). Each product is rounded before summation. Sums start at positive zero and proceed in index order. Binary32 operations use round-to-nearest, ties-to-even, gradual underflow, separate multiplication and addition, and correctly rounded square root and exponential. The graph uses the rounded attention scores, subtracts their maximum before exponentiation, sums the weights and divides by the rounded sum. All intermediates must be finite. **Strict correctness** means the score of the largest input symbol exceeds every rival score. A tie at the top fails this test. Changing the arithmetic, including reassociation in an inference library, requires a separate argument.

**Strict accuracy** is the fraction of all $V^K$ inputs that pass this test under direct evaluation. **Coverage** is the fraction for which a certificate proves the test. Both use the entire input domain as denominator. Rejection by a sufficient test leaves the answer open.

### One order per block

For example, suppose the model is correct on $(1,2,3,3,3)$ but fails on $(1,1,3,3,3)$ and $(2,2,3,3,3)$. All three have final symbol 3, maximum 3 and two smaller prefix entries. Their sets of distinct smaller symbols are $\lbrace 1,2\rbrace$, $\lbrace 1\rbrace$ and $\lbrace 2\rbrace$. Whichever of 1 and 2 comes last in the order, the correct input shares that last symbol with a failure. This is a hypothetical example.

In general, a block (called a *root* in the data) fixes the last symbol $q$, maximum $m$ and number $n$ of prefix entries below $m$. For $n\gt 0$, order the symbols $0,\ldots,m-1$ and group by the last-ranked member of the set of smaller prefix symbols. Ranks start at one. Group $r$ has size

$$
w_r=\binom{K-1}{n}\bigl(r^n-(r-1)^n\bigr).
$$

Choose the $n$ positions. Among assignments from the first $r$ symbols, subtract those that never use rank $r$. When $n=0$, the prefix consists entirely of $m$, so each such block is a singleton checked separately.

The proof accepts or abstains on each **whole** group. A cut is a switch between acceptance and abstention at adjacent ranks. The study allowed zero, one, two or all available cuts per block. At full budget, each rank can be decided independently. The [C3 argument](../scale/CHAIN.md) allows certified ranks to move earlier under the smaller budgets when their predecessor sets shrink. The primary comparison uses **full budget**.

The [joint S1 test](../scale/THEORY.md) bounds every target-minus-rival margin after multiplication by a positive scaled denominator. It uses a common real scale in the inequalities to enclose attention weights without enumerating the actual score maximum. This leaves graph F unchanged. The proof minimizes the sum of positionwise lower bounds over legal assignments in the group, coupling signal and rounding loss. Each rival must clear at least 16 units of $2^{-44}$. This suffices for a strict win. A failed lower bound supplies no counterexample.

The [order search](../configs/CHOICE.md) evaluates three candidates from the weights, before the direct reference labels are opened.

- **N** uses increasing symbol value.
- **C** first tests each symbol alone in all $n$ low positions. Sort passing symbols by increasing number of compatible failing symbols. A passing $a$ is compatible with a failing $b$ if every assignment using only those two low symbols and containing $a$ passes S1. Insert each failing symbol just after the last passing symbol incompatible with it, or at the start if there is none.
- **P** reuses C if C reaches the upper bound from those compatibility tests. Otherwise it builds the order backwards, removing symbols certifiable in last place and using improvement of the weakest bound to guide the next deletion when none passes. The resulting order is checked again.

Choose the largest verified count **within each block**, breaking ties in the order N, C, P. Only one order is used there. The separate single-position risk order M is a diagnostic. Searching costs extra time. Including N guarantees a weak increase in count, while some previously certified inputs can be lost.

## Three prespecified tests

The model is the statistical unit. Each combination of length $K$ and vocabulary size $V$ is analyzed separately. Inputs, groups, rivals and repeated timings from one model do not supply independent replicates. The protocol required complete data, a 95% interval entirely on the favorable side of the threshold, and a one-sided exact sign test with Holm-adjusted $p\le 0.05$ across the three tests.

| Endpoint and threshold | Estimate | 95% model interval | Strictly favorable | Adjusted $p$ |
|---|---:|---:|---:|---:|
| 4–64, median optimized / reference time for identical evidence below 0.80 | 0.307039 | 0.304081–0.311845 | 96/96 | $3.79\times 10^{-29}$ |
| 4–64, median complete proof / optimized exhaustive scan time below 1 | 0.305877 | 0.297882–0.314407 | 96/96 | $3.79\times 10^{-29}$ |
| 5–64, mean gain over N above 0.1 percentage points | +0.493421 | 0.384307–0.607330 | 31/32 | $7.68\times 10^{-9}$ |

All three met the decision rules. The paired bootstrap used 10,000 draws of models with replacement, PCG64 seed 202612222 and the 2.5th and 97.5th percentiles. The sign test asks whether the probability of crossing the threshold exceeds one half. The interval addresses the mean in the third row. All 32 gains were positive, with a minimum of 0.088067 percentage points. Both timing ratios use the same Windows host and can depend on load, caching and temperature. The two ratios have different denominators and cannot be multiplied.

## Coverage at the same structural budget

The [rank review](review_rank/README.md) gives the per-order results. The [C1 upper bound](../scale/CHAIN.md) uses single-symbol and two-symbol obstructions to limit how late a passing rank can occur. It bounds attainable coverage **under S1**. It can be loose even at full budget. The gain in percentage points (pp) is computed before rounding.

| Model table | Models | Natural % | Selected % | C1 bound % | Gain (pp) | At least 0.1 pp |
|---|---:|---:|---:|---:|---:|---:|
| [4–64](../results/confirm_v1/report/4-64.csv) | 96 | 99.615906 | 99.853540 | 99.853571 | 0.237634 | 61 |
| [5–64](../results/confirm_v1/report/5-64.csv) | 32 | 99.114064 | 99.607485 | 99.607573 | 0.493421 | 31 |
| [10–64](../results/confirm_v1/report/10-64.csv) | 32 | 96.711444 | 97.281159 | 97.281735 | 0.569714 | 32 |
| [20–64](../results/confirm_v1/report/20-64.csv) | 32 | 93.350519 | 93.630028 | 93.636098 | 0.279509 | 28 |
| [10–128](../results/confirm_v1/report/10-128.csv) | 16 | 93.084074 | 93.699223 | 93.699985 | 0.615148 | 16 |

All 208 models gained and 168 reached 0.1 pp. These are descriptive counts. The multistage procedure includes controls and upper bounds. Median costs for the same rows follow.

| Shape | End-to-end (s) | Search (s) | Independent checks (s) | Evidence (bytes) |
|---|---:|---:|---:|---:|
| 4–64 | 3.290 | 0.197 | 1.704 | 139,225.5 |
| 5–64 | 3.934 | 0.252 | 2.076 | 197,576.5 |
| 10–64 | 7.484 | 0.602 | 3.996 | 433,563.5 |
| 20–64 | 15.453 | 1.610 | 8.375 | 826,066.5 |
| 10–128 | 39.563 | 7.776 | 23.349 | 4,040,081 |

The review reconstructed 14,336 query rows. Of 3,399,248 blocks with $n\gt 0$, 3,363,374 attained the full-budget C1 bound and retained the other checked orders' certified sets there. Count equality at one or two cuts can still lose inputs. The long domains have combinatorial coverage lower bounds and independent dynamic-programming checks. Across all five cohorts, 53,248 uniform and 1,716 targeted checks followed sealing. The targeted checks are stress tests. None of these samples establishes exact accuracy on a long domain.

### Reading the length-five gap

Across $32\cdot64^5=34{,}359{,}738{,}368$ model–input pairs, N certified 34,055,333,100. The selected orders certified 34,224,871,352, a net increase of 169,538,252. Of 34,329,498,966 strict wins, **104,627,614 remained uncertified**. In the chosen orders, 104,626,920 of those shared groups with failures and 694 belonged to all-correct groups that S1 missed. For length four the corresponding counts were 1,226,467 and 53.

These counts describe the groups actually chosen. A [retrospective optimization](../../phase3f/ATTRIBUTION.en.md) on the same models asked what **any** order could achieve. For length five, 104,601,762 correct pairs were individually unreachable (99.975% of the gap). Requiring one order per block cost another 16,445 in joint coverage. Together these account for 104,618,207 (99.991%). The maximum further net gain was 5,489 from optimizing the order under S1 plus 3,918 from optimizing with exact labels. The latter comparison allows the order to change again, which explains why 3,918 differs from 694. The total of 9,407 is a difference of optima relative to the selected policy. It gives no guarantee of retaining every earlier input. The [proof](../../phase3f2/PROOF.en.md) and [checker audit](../../phase3f2/AUDIT.en.md) describe the subsequent verification.

## Exhaustive references and a more flexible proof

For the two short domains the protocol sealed the certificates before consulting a direct FP32 evaluation (F0). Length four used two MPFR-based scans. Length five used MPFR tables and an ordered C++ scan, with an integer check of top ties. The [sparse complement proof](../fast/SOUNDNESS.md) can subdivide rectangles of inputs and check local exceptions, down to singletons. This richer procedure can settle inputs that whole ranks cannot. It applies here for finite weights of magnitude at most $2^{12}$ and under its own range and arithmetic checks.

| Length | Model–input pairs | Strict wins | Target below best | Target tied for best | Initial unresolved band | Wins in band | Wins by singleton in band |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1,610,612,736 | 1,609,480,349 | 1,132,387 | 0 | 297 | 129 | 129 |
| 5 | 34,359,738,368 | 34,329,498,966 | 30,239,396 | 6 | 9,680 | 4,930 | 3,564 |

The complete proof matched all 31,371,789 non-strict input IDs across 35,970,351,104 pairs, with no observed false acceptances, false rejections, missed wins or unresolved cases. Of 16 length-five top ties, ten tied above the target. All 297 length-four cases in the initial band required singletons. The length-five band also included 4,744 strict losses and six target ties. Initial rectangles and final leaves can have different sizes.

Three versions gave identical sets. Median times in the initial concurrent batch were 1.239, 1.001 and 0.673 s at length four and 1.744, 1.458 and 1.096 s at length five, for paired columns, separate columns and separate columns with rival screening, respectively. Separating columns enlarged the band from 198 to 297 and from 7,215 to 9,680 but allowed more shared computation. Screening preserved the separate-column evidence byte for byte. The paired timings below were taken separately.

The older signal-H tree missed 69 strict wins at length four. Its frontier refinement recovered 68 and left one win and two losses unresolved. The complete proof covered 54 of the 69 in bulk and 15 at terminal checks. The [case ledger](corner/misses.csv) identifies 57 in mixed groups and 12 in pure groups. Among [three final-rounding cases](corner/outcomes.json), only model 61045 on $(11,6,5,10)$ won. The two columns differed by $9/32$ of the local spacing before the last rounding and by $2^{-19}$ afterward.

## Timing the same delivered set

**Identical evidence.** The [original tree pipeline](../pipeline.py) yielded byte-identical proofs on all 96 length-four models. Both cold runs included front-end work, compilation within table construction, search, writing, clearing state, rebuilding and verification. Table construction became faster while search and verification became slower. The median paired reduction was 69.30%. The tree and its coverage were unchanged. Times are in seconds, with each column summarized separately.

| Version | Build | Search and generate | Save | Rebuild | Verify | Total | Compressed bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reference | 14.645 | 0.179 | 0.028 | 14.708 | 0.191 | 29.815 | 209,768 |
| Optimized | 3.499 | 1.005 | 0.028 | 3.499 | 1.018 | 9.132 | 209,768 |

**Identical non-strict IDs.** Under the [paired protocol](../configs/SPEED.md), both sides took the same weights and returned the complete set of non-strict IDs in memory. One side generated, serialized, reloaded and independently verified a sparse proof, then materialized the IDs. The other performed one optimized scan without producing a proof. The precompiled comparison used logical CPU 2, with three pairs per length-four model and one per length-five model. The first order was randomized, then alternated. Compute the ratio within each pair, then the median within each model and finally the median across models.

| Shape | Proof (s) | Scan (s) | Paired ratio | 95% interval | Ratio charging both builds | Compressed bytes |
|---|---:|---:|---:|---:|---:|---:|
| 4–64 | 0.605254 | 1.978639 | 0.305877 | 0.297882–0.314407 | 0.641048 | 2,459.5 |
| 5–64 | 1.014526 | 127.509137 | 0.008009 | 0.007867–0.008045 | 0.023525 | 105,306 |

| Stage, median seconds | 4–64 | 5–64 |
|---|---:|---:|
| Load and prepare | 0.09269 | 0.10498 |
| Search, generate and check local cases | 0.18410 | 0.35636 |
| Write and synchronize | 0.00431 | 0.00992 |
| Clear and rebuild | 0.10062 | 0.11513 |
| Reload | 0.00478 | 0.00922 |
| Verification replay | 0.21432 | 0.40215 |
| Materialize IDs | 0.00061 | 0.01856 |
| Separate integer audit at initial sealing | 0.00542 | 0.54581 |

The last row was paid during initial sealing and excluded from the paired call. Local checks share a native loop with generation. The [timing receipts](../results/confirm_v1/timing/) record the stages. The certificate contains no subsequent F0 labels. The roughly 125-fold reciprocal ratio at length five is descriptive, based on one pair per model on this machine.

The build scenario adds measured compilation times of 2.032 s for the proof and 2.138 s for the scan. The [timing review](review_timing/README.md) checked all 320 pairs, reconstructed non-strict IDs from binary proofs, and replicated the three statistical tests. If only the proof incurs compilation, the simulated median first-use ratio at length four is 1.332765 (slower on every model), falling to 0.820124 over two uses (faster on every model). At length five the first-use ratio is 0.023919. With build cost $B$ and precompiled proof and scan times $P\lt S$, the proof costs less over $h$ identical calls if $h\gt B/(S-P)$. These scenarios use arithmetic on recorded times.

A [separate memory probe](resources/summary.json) on one model of each short shape measured proof and scan peaks of 92.33 and 61.04 MiB at length four, 105.29 and 201.96 MiB at length five. These include interpreter and libraries. The five main cohort maxima, in coverage-table order, were about 1,002, 258, 126, 187 and 573 MiB, below the 4 GiB limit. Evidence for a general memory saving is insufficient.

## What the additional checks establish

### Original numerical hypotheses

In the [review of the four earlier partitions](review_numeric/README.md), F3 minimized signal and maximized loss separately, while F4 bounded them jointly. Across 2,468,480 potentially overlapping group calls, both passed 2,274,054 and both failed 194,426. All prechecks agreed and none were unresolved. At least 829,031 rational lower bounds strictly improved, yet zero groups changed verdict. On the fixed trigger list the H and [local N](../numerics/METHODS.md) refinements added 68 and 79 inputs respectively. The extra 11 were singletons. Replacing the half-ULP radius by a mixed radius lost one net input under H and none under local N. Here N denotes a numerical method, separate from natural symbol order.

On the different S1 natural-rank partition the joint test gained over the separated test on 1, 4, 21, 26 and 14 models in table order. Mean gains were about 0.0000038, 0.0000224, 0.0003862, 0.0035352 and 0.0002150 pp respectively. These observations leave the earlier F4 result and the [historical 517 misses](../diagnostics/REPLAY.md) unchanged.

The [P7 review](review_prediction/README.md) examined forecasts from weights for the 96 length-four models. For the gains from changing the split, applying H and extending to the frontier, mean squared errors after a signed-log transform were 0.174655, 0.037063 and 0.167184. All three passed the intersection–union tests against five fitted controls, Holm adjustment across targets and the mean-loss requirement against zero. Against zero, H won on 38 models, lost on 57 and tied on one. The frontier forecast won on 23 and lost on 73. Predicting took about a quarter second and partially recomputed the geometry. Reduced average loss in this training regime does not establish general predictability, a causal explanation or a cheaper certification pipeline.

### Retaining earlier certificates and changing input weights

A [post hoc set comparison](../distribution/confirm/summary.json) restricted the choice to candidates retaining all natural-order certificates in each block. This still improved counts on all 208 models. Unrestricted selection lost seven previously certified pairs at length four. At length five, it gained 169,538,893 pairs and lost 641, giving the reported net increase of 169,538,252.

| Shape | Models losing any N inputs | Unrestricted gain (pp) | Gain retaining N (pp) | Critical $\kappa$ |
|---|---:|---:|---:|---:|
| 4–64 | 2/96 | 0.237634 | 0.237633 | 739.44 |
| 5–64 | 10/32 | 0.493421 | 0.493327 | 514.29 |
| 10–64 | 29/32 | 0.569714 | 0.568788 | 652.72 |
| 20–64 | 30/32 | 0.279509 | 0.275032 | 285.99 |
| 10–128 | 16/16 | 0.615148 | 0.614264 | 850.01 |

The last column applies [formula M3](../distribution/CAPACITY.md) to the fixed unrestricted and natural sets. With $\nu$ uniform over pooled model–input pairs within a shape, it gives the smallest $\kappa$ allowing equal coverage under $1/\kappa\le dp/d\nu\le\kappa$. Orders were held fixed. Keeping models equally weighted under the new distribution would require a separate check. In the earlier length-four signal and midpoint trees the exclusive counts were 12,811 and 18, giving a critical factor of 26.68.

### Anonymous reconstruction

A [separate challenge](anonymous.py) replayed two proofs on the earlier 183 and the new 96 length-four models. The controller ordered raw NPZ weight bytes by SHA-256. Workers received anonymous bytes and a CPU number. After initialization, Python audit hooks blocked file access, directory traversal, subprocesses and networking during generation, parsing, replay and ID extraction. The controller obtained worker digests before consulting earlier certificates and failure summaries.

[All 279 results](anonymous.json) matched normalized frontier content, binary two-sided proofs and non-strict ID digests. No monitored external fetch was observed. This supports reconstruction without supplying seeds, prior signal trees, the 517 historical cases or F0 labels. The hooks do not certify information flow through native libraries, the compiler or the operating system. This exercise reused a compiled kernel and supplied no timing comparison.

## Reproduce the length-five totals

Run from the repository root in PowerShell with Python 3 and assertions enabled. This read-only check compares the [CSV](../results/confirm_v1/report/5-64.csv) with each model's [sealed rank counts](../results/confirm_v1/proof/5-64/62001/evidence.json) and [direct reference](../results/confirm_v1/proof/5-64/62001/truth.json). The example links show the first model. No training, compiler or third-party package is needed.

```powershell
@'
import csv, json
from pathlib import Path

base = Path("experiments/fp_certification/phase3e2/results/confirm_v1")
with (base / "report/5-64.csv").open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
assert sorted(int(r["seed"]) for r in rows) == list(range(62001, 62033))
assert len({r["weights"] for r in rows}) == 32
for r in rows:
    folder = base / "proof/5-64" / r["seed"]
    evidence = json.loads((folder / "evidence.json").read_bytes())
    truth = json.loads((folder / "truth.json").read_bytes())
    assert r["weights"] == evidence["weights"] == truth["weights"]
    assert int(r["domain"]) == truth["domain"] == 64**5
    for key in ("natural_full", "adaptive_full", "upper_full"):
        assert int(r[key]) == evidence["rank"]["actual"][key]
    for key in ("strict", "wrong", "target_ties"):
        assert int(r[key]) == truth[key]
    assert truth["strict"] + truth["wrong"] + truth["target_ties"] == 64**5
    gap = truth["strict"] - int(r["adaptive_full"])
    assert gap == int(r["mixed_adaptive"]) + int(r["pure_adaptive"])

def total(key):
    return sum(int(r[key]) for r in rows)

d, n, a, t = map(total, ("domain", "natural_full", "adaptive_full", "strict"))
print(d, n, a, t, t-a)
print(*(round(100*x/d, 6) for x in (n, a, t, a-n)))
'@ | python -B -
```

The first line gives the domain, natural coverage count, selected count, strict wins and remaining gap. The second gives the first two coverage rates, strict accuracy and gain in percentage points.

```text
34359738368 34055333100 34224871352 34329498966 104627614
99.114064 99.607485 99.911992 0.493421
```

For deeper checks, see the [rank replay](review_rank/REPLAY.md), [paired timing replay](review_timing/README.md) and [archive instructions](../REPLAY.md). These distinguish reading sealed records from recompiling, obtaining fresh timings or retraining.

**Public archive.** For a byte check, run `python -B -m publication.verify_phase3e2` from the root of a clean checkout of `0f49314910b49ec66613df6f8909b7c10b49663b` with Python 3.12. The [public verifier](../../../../publication/verify_phase3e2.py) uses the [frozen inventory](../INVENTORY.json) and [17 documented redactions](../../../../publication/phase3e2-redactions.csv) of local paths. The original local `analysis.release` reports those 17 differences on a public copy. Both inventory checks detect extra files, including this translation.
