# Research Vision

## Research objective (revised 2026-12-30)

> Establish whether **cross-depth encoder communication** and **disagreement-guided parallel refinement** provide measurable benefits for non-autoregressive text generation.

Working name: **CEPR-Net**. It is a temporary label and carries no novelty claim.

## Active architecture (Branch A only)

1. **Serial encoder:** E1 → E2 → E3 (→ E4). We study how representations evolve with depth.
2. **Cross-encoder communication:** one mathematically clean mechanism first. It is compared against an otherwise identical, parameter-matched encoder without it.
3. **Parallel decoder branches:** K branches read the same encoder memory and the same masked output canvas and predict every position simultaneously. There is no autoregressive decoding inside any branch.
4. **Disagreement-guided iterative refinement:**
   - Per-position disagreement between branches (e.g. generalised JSD) decides which positions to re-mask and re-predict.
   - We compare it against confidence-based and fixed schedules, learned selection, and adaptive/learned stopping.
   - We first **validate** whether disagreement predicts token errors at all.

Decoder configurations to compare in Stage 7: parallel (the initial implementation), hierarchical, iterative, and combined.

## Framing (from the literature review)

The individual building blocks exist:
- Mask-Predict / CMLM for the canvas and confidence re-masking;
- DLCL, Dou 2018 and transparent attention for cross-layer aggregation;
- ensemble/committee disagreement as uncertainty, from the uncertainty-estimation literature.

The open questions are whether these combine usefully for NAR text generation, and whether **inter-branch disagreement** is a better refinement signal than single-model confidence. This is an analysis study, and negative results are reportable outcomes.

## Baselines

1. Small AR Transformer (KV cache, greedy; beam reported separately).
2. Vanilla NAT.
3. Mask-Predict.
4. CEPR-Net.

## Suspended (kept only as future-research notes)

- Branch B: hierarchical parallel generation.
- Branch C: independent cooperative generation.
- Multimodal extensions.
- Merging small language models.
- Large-scale language modelling.

## Claims we will not make

- State-of-the-art results, or competitiveness with large LMs, from CPU-scale experiments.
- "Faster than AR" without end-to-end CPU wall-clock latency at batch 1 and batch 32 against a KV-cached AR baseline.
- Novelty for any component without a literature check.
- That disagreement is an uncertainty signal, before its correlation with actual token errors is measured.
