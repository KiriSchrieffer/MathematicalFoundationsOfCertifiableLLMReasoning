# Limits of groupwise transformer certification

**How many correct predictions must a proof miss if it accepts or rejects whole groups of inputs?**

[Gross et al. (NeurIPS 2024)](https://proceedings.nips.cc/paper_files/paper/2024/hash/90e73f3cf1a6c84c723a2e8b7fb2b2c1-Abstract-Conference.html) derived accuracy lower bounds for small transformers trained to predict the largest symbol in a sequence (Max-of-$K$). I studied the limits of one way to group those sequences. Each model has one layer and one attention head. A prediction counts as correct only if the maximum symbol strictly outscores every rival under a fixed sequence of FP32 operations.

Suppose the model gets $(1,2,3,3,3)$ right but fails on $(1,1,3,3,3)$ and $(2,2,3,3,3)$. Group inputs by whichever smaller prefix symbol comes last in a chosen order. Whichever of 1 and 2 comes last, the correct prediction shares a group with a failure. I proved [exactly when every order forces such a collision](experiments/fp_certification/phase3f2/PROOF.en.md#union-criterion-for-individual-coverage).

Across 32 models and all $64^5$ inputs per model, choosing the best of three orders per block raised **certified coverage from 99.1141% to 99.6075%**. Strict accuracy was **99.9120%**. Even with perfect labels and unrestricted choice of order, the grouping rule accounts for **99.991%** of the remaining gap. This limit applies to this proof method on these models. It says nothing about the reasoning ability of general language models.

**[Read the project guide and reproduce a check](experiments/fp_certification/phase3f2/README.md)** · [中文研究入口](experiments/fp_certification/README.md)

| Research question | English | 中文原文 |
|---|---|---|
| What did the study specify before training? | [Experiment](experiments/fp_certification/phase3e2/analysis/PRIMARY.en.md) | [主前瞻](experiments/fp_certification/phase3e2/analysis/PRIMARY.md) |
| What can the verifier prove? | [Proof](experiments/fp_certification/phase3f2/PROOF.en.md) | [可靠性论证](experiments/fp_certification/phase3f2/PROOF.md) |
| Where do the 104,627,614 correct but uncertified pairs come from? | [Gap analysis](experiments/fp_certification/phase3f/ATTRIBUTION.en.md) | [精确归因](experiments/fp_certification/phase3f/ATTRIBUTION.md) |
| What did a separate program check on the same weights? | [Verification audit](experiments/fp_certification/phase3f2/AUDIT.en.md) | [可靠性审计](experiments/fp_certification/phase3f2/AUDIT.md) |

The [research snapshot](https://github.com/KiriSchrieffer/MathematicalFoundationsOfCertifiableLLMReasoning/tree/0f49314910b49ec66613df6f8909b7c10b49663b/experiments/fp_certification/phase3f2) contains the experiment, retrospective analysis and audit. The English guides were added later. The snapshot remains fixed.
