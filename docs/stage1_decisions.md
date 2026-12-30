# Stage 1: Binding Design Decisions (orchestrator)

These decisions resolve the conflicts found in `docs/reviews/stage0_review.md` and apply the revised directive of 2026-12-30. Both `mathematical_architecture.md` (v0.2) and `experimental_methodology.md` (v1.1) must conform to them. If a revision needs to change one, flag it in that document's change log instead of silently diverging.

## D1. Scope

Only Branch A is active, under the working name **CEPR-Net**, with four components:

1. Serial encoder E1→…→En.
2. Cross-encoder communication (one mechanism first).
3. Parallel decoder branches on a shared encoded representation and a shared output canvas.
4. Disagreement-guided iterative refinement.

Branches B and C, multimodal work and SLM merging are suspended; their existing text becomes future-work notes only. The four decoder configurations (parallel / hierarchical / iterative / combined) stay in the design. Implementation starts with **parallel** only, and the others are compared in Stage 7.

## D2. Single parameter-matching rule (fixes M4)

- **Reference budget:** the minimal CEPR-Net, with the exact count set in architecture v0.2.
- **Primary matching:** every model in a comparison has **total trainable parameters within ±3%** of the reference. Tied embeddings are counted once. Matching is done by changing **FFN width only** (encoder FFN for encoder-side ablations, decoder FFN for decoder-side ones). Depth and d_model stay fixed. Exact counts are logged.
- **Compute is reported separately, never folded into the matching:**
  - analytic FLOPs per sentence at the iteration count actually used;
  - measured latency.
- **Decoder-block evaluations:** comparisons that vary iterations or branch count also report A = (decoder-block evaluations per sentence). Iteration-budget ablations compare at **equal A** where stated.
- **Exceptions:** a model whose design is meant to be cheaper (e.g. shared-weight iterative branches) is listed as **unmatched**, with its count and Δ%.

## D3. Four baselines (directive §4)

1. **AR Transformer:** same tokenizer, same d_model and encoder; decoder depth matched per D2.
   - Inference uses an **incremental KV cache**.
   - **Main latency comparison uses greedy decoding.** Beam (k=4) quality and latency are reported in a separate row and never mixed into the main comparison.
   - Same thread count and the same batch-1 and batch-32 protocols.
2. **Vanilla NAT:** single decoder, length predictor, one pass (I=1), same canvas.
3. **Mask-Predict (CMLM):** single decoder, confidence-based re-masking, iteration counts I ∈ {1, 2, 4, 8}.
4. **CEPR-Net:** minimal configuration.

All four use the same data, the same tokenizer, the same token budget, the same optimizer recipe (lr tuned per model family on val_select only, using the same small grid) and the same evaluation code.

## D4. Disagreement: definitions to formalise

Branch k ∈ {1..K} outputs a distribution p_k(·|i) at canvas position i. Let p̄_i = (1/K) Σ_k p_k(·|i).

| Measure | Definition |
|---|---|
| **Generalised JSD** (primary) | d_i = H(p̄_i) − (1/K) Σ_k H(p_k(·\|i)). This is the epistemic/mutual-information term of the total-uncertainty decomposition. |
| Argmax disagreement | fraction of branch pairs whose argmax differs |
| Total entropy | H(p̄_i) |
| Confidence (control) | 1 − max_v p̄_i(v), i.e. the Mask-Predict signal applied to the fused distribution |

**Validation before use:** measure the AUROC and AUPRC of each signal for predicting token-level errors (argmax(p̄_i) ≠ reference token, on length-correct canvases) on val_eval.

- Disagreement is retained as the refinement policy only if it beats the confidence control or adds to it (in a combination) by a margin larger than seed variance.
- Branch diversity is not assumed. If branches collapse (JSD ≈ 0, high CKA), that is reported as a finding before any diversity mechanism is added.

## D5. Data and selection (fixes M3, M6)

- **One primary dataset** with a clearly documented, permissive license that allows research use. Licenses must be verified from a primary source (dataset paper, official repo or data card). Non-commercial and unclear licenses (QQP, WikiAuto/ASSET) are **excluded**.
- **Splits:**
  - use official splits where they exist;
  - any extra split is made by hashing a normalized key (SHA-1) with a fixed salt, **never in key order**;
  - near-duplicate leakage is checked across all splits.
- **Validation** is divided into **val_select** (checkpoint selection and lr grid) and **val_eval** (ablation and configuration comparison). These are disjoint and fixed.
- **Test** is evaluated exactly once per final model, at the end of Stage 9.
- The BPE tokenizer (target V ≈ 4k, joint) is trained on the training split only.

## D6. Training budget (fixes B1, M9)

- **Throughput planning number:** the measured **708–902 tok/s** for an 11.5M model. Plan at **800 tok/s**, scaled by the measured throughput of the actual model during Stage 4 before any long run.
- **Budget:** each run has a **fixed token budget**. There is **no wall-clock truncation**, so heavier models take longer rather than seeing fewer tokens. The runtime estimate is recorded before launch.
- **Warmup** is at most 10% of total steps.
- **Seeds:** screening uses 1 seed; finalists use 3.
- **Feasibility check:** the whole active plan must be costed in CPU-hours and fit about 60 CPU-hours for Stages 5–8, with the run list in priority order so it can be cut from the bottom.

## D7. Distillation

Main comparisons use **raw data**. AR sequence-level distillation is an optional, separately controlled experiment, run only if budget remains:

- the teacher is trained on the training split only;
- all four models are compared under the same data condition.

## D8. Evaluation (fixes B2)

- **No composite score.** Each dimension is reported separately: quality, semantic preservation, grammatical quality, exact task metric, latency (batch 1 and batch 32), iterations, params and peak RSS.
- **Pareto fronts** are drawn over (quality, latency) and (quality, params).
- **Input copying:** any source-similarity metric is reported alongside a copy-rate diagnostic and never rewarded on its own.

## D9. Cross-document reconciliation (after architecture v0.2 and methodology v1.1)

1. **Ablation labels:** the directive's labels are authoritative in both documents.

   | Label | Comparison |
   |---|---|
   | A / B | encoder without vs with cross-encoder communication (A2(i), parameter-matched) |
   | C | single decoder (K=1×4 blocks) vs multiple parallel decoders (K=2×2) |
   | D / E | parallel decoding without refinement (I=1) vs with disagreement-guided refinement (I ∈ {2,4,8}). The policy comparison (random / confidence / JSD / rank-combined / learned error head, plus the cheap controls) is a sub-study of E, run at matched forward passes. |
   | F | fixed refinement schedule vs adaptive refinement (threshold stopping) |
   | G | fixed stopping (fixed I) vs learned stop head |
   | H | branch counts K ∈ {1,2,3,4}, with 4 total decoder blocks where possible (K=3 uses 3×1 with FFN matching, per architecture v0.2) |
   | H_dis | disagreement-vs-error validation study (AUROC/AUPRC/rejection curves) |
   | H_div | diversity mechanisms; run only if branch collapse is observed |

2. **Reference model:** architecture v0.2's recommended CEPR-Net minimal, **6,767,177 params**: 3 encoder layers, d=256, h=4, encoder d_ff=768, K=2×2 decoder blocks, V=4096, A2(i). All matched counts come from architecture v0.2's table, and the methodology budget is costed against these models.
3. **Lengths:** S_max = T_max = 64 BPE tokens. Training pairs whose target exceeds T_max are dropped from training only (count logged). Evaluation references are never dropped; the fraction of eval references longer than T_max is reported.
4. **Authority:** the architecture document is authoritative on model definitions, losses (including per-branch loss terms), refinement policies and the stop-head variants. The methodology document references these definitions and does not redefine them.
5. **Error head and stop head:** fit on self-generated canvases from the **training split**, with thresholds and hyperparameters tuned on **val_select**. Comparisons use val_eval. This is consistent with D5.
6. **GLAT/CTC (M10):** not among the four directive baselines; stays a reserve row. The deep-encoder/shallow-decoder AR (6+1) stays as a 1-seed supplementary row.
