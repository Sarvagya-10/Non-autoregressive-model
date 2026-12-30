# Research Vision

## Question

Can a text-to-text model that generates output the way image models generate images (establish a complete output canvas, predict many positions at once, coordinate them, then refine iteratively) be made competitive with autoregressive (AR) decoding at small scale? And which architectural mechanisms actually contribute?

## Framing after the literature review (Stage 1 input)

The literature review ([literature_review.md](literature_review.md)) finds that **each building block already exists individually**:

- masked canvas and length prediction: Mask-Predict/CMLM
- iterative refinement: Lee et al. 2018 and masked diffusion LMs
- cross-layer aggregation: Dou 2018, DLCL, transparent attention
- coarse-to-fine generation: PAIR, NACF
- multi-decoder and consensus approaches

The project is therefore framed as a **combination and controlled-analysis study**, not as the invention of new primitives. The questions that appear least investigated:

1. Does cross-depth encoder communication help **NAR** decoding more than it helps AR decoding?
2. Do multiple decoder branches that cooperate on **one shared NAR canvas** learn complementary representations? And is **branch disagreement** a better re-masking signal than token confidence (Branch C)?
3. Can a learned halting criterion reduce refinement passes at fixed quality?
4. Under honest CPU wall-clock measurement, when does parallel generation actually beat a KV-cached AR baseline?

## Branches

| Branch | Idea | Priority |
|---|---|---|
| A | Serial encoder + cross-encoder attention + decoder branches (parallel / hierarchical / iterative / hybrid) + masked canvas + iterative refinement | Main; implemented first |
| B | Hierarchical coarse-to-fine parallel generation | After a reproducible Branch A baseline |
| C | Cooperative multi-decoder generation (cross-decoder attention, gated fusion, consensus, disagreement-based refinement) | After Branch A |

## Out of scope until Stage 10

Merging small language models, multimodal inputs, and multimodal generation.

## Claims we will not make

- State-of-the-art performance, or competitiveness with large LMs, based on CPU-scale experiments.
- "Faster than AR" without end-to-end wall-clock latency at batch 1 and at batch 32 against a KV-cached AR baseline.
- Novelty for any component without a citation check.
