# Research Log

Entries are chronological. Every number cites the file that produced it.

---

## 2026-12-30: Stage 0, environment and repository inspection

### Environment (source: `experiments/reports/environment.json`)

| Item | Value |
|---|---|
| CPU | 13th Gen Intel Core i7-1360P: 12 cores (4P + 8E), 16 threads, AVX2, no AVX-512/AMX |
| RAM | 15.69 GB total, **~2.5 GB available** at inspection time (the rest is used by other processes) |
| Disk | 110 GB free |
| OS / Python | Windows 11 (build 26300), Python 3.11.9 |
| PyTorch | 2.11.0+cpu, MKL + oneDNN + OpenMP available, CUDA unavailable |
| Installed | numpy 1.26.4, datasets 2.19.1, transformers 4.40.2, tokenizers 0.19.1, sentence-transformers 5.1.0, rouge_score, pytest, PyYAML, psutil |
| Missing | sacrebleu, bert_score, sacremoses (needed by Stage 5) |
| Tooling | git present, GitHub CLI `gh` absent |

### CPU calibration (source: `experiments/reports/cpu_benchmark.json`)

Reference model: `nn.Transformer`, d=256, 4 heads, FFN 1024, 4+4 layers, V=8000, 11.48M params. Workload: batch 32 × 32 src + 32 tgt tokens, forward + backward + AdamW, fp32.

| Threads | s/step | tokens/s (saved run) | tokens/s (earlier unsaved run) |
|---|---|---|---|
| 4 | 2.89 | 708 | 752 |
| 8 | 2.47 | 830 | 872 |
| 12 | 2.37 | 865 | 898 |
| 16 | 2.27 | 902 | 910 |

**Observations**
- Scaling beyond 8 threads is weak (+9% from 8 to 16 threads), consistent with the hybrid P/E-core design.
- Run-to-run variation is 1–6% with nothing else changed. Latency comparisons must use repeated measurements, and differences below about 6% should not be treated as real without them.
- **bf16 autocast:** a 10-step run had not finished after more than 10 minutes. Without AVX512-BF16/AMX, bf16 is emulated and unusable here, so all training is fp32.
- **Deviation from plan:** `experimental_methodology.md` budgeted at 1.5–3k tokens/s. Measured throughput is about 0.9k tokens/s, so its ~56 CPU-hour estimate for the primary task is about 2× optimistic (~125 h at 0.9k tokens/s). Mitigations, to be decided in the Stage 5 plan:
  - smaller BPE vocabulary (the V×d output projection is a large share of the compute)
  - 3 seeds only for tournament finalists, 1 seed for screening
  - token budgets reduced per the methodology's own rule
  - the 8 threads / 4 workers question is re-measured with the real model at Stage 3

### Repository assessment

- **Remote** `github.com/Sarvagya-10/Non-autoregressive-model`: public and **empty** (no commits, no branches). No existing work to preserve.
- Cloned to `non-autoregressive-model/`. Structure follows the directive with no changes so far.
- **No LICENSE file was added:** choosing a license is the owner's decision.

### Stage-0/1 investigations (run in parallel by three agents)

| Deliverable | Agent | Status |
|---|---|---|
| `docs/literature_review.md` | Literature researcher | Draft complete. 112 papers; arXiv IDs checked against the arXiv API |
| `docs/mathematical_architecture.md` | Architecture researcher | Draft v0.1. Not yet independently reviewed |
| `docs/experimental_methodology.md` | Experimental scientist | Draft. Dataset facts verified via HF API; throughput estimates superseded (see above) |

**Key findings (literature):** no individual component is novel. A4+A5 are essentially Mask-Predict/CMLM. A2 is covered by DLCL, Dou 2018 and transparent attention. Coarse-to-fine generation (B) is covered by PAIR and NACF. The most open questions are:
- a shared-canvas cooperative multi-decoder that uses branch disagreement as the re-masking signal (C)
- learned halting for NAR text
- whether cross-depth mixing helps NAR more than AR

**Key design decisions (architecture draft):**
- **Minimal Stage-3 model:** 3-layer encoder + A2(i) learned layer aggregation + 2 parallel decoder branches × 2 blocks + length classifier + Mask-Predict refinement; 8.74M params at V=8000. The matched single-decoder baseline has 8.74M (Δ = 0.02%).
- **Compute budget:** branch configs are compared at equal decoder-block evaluations, A = I·K·L_b.
- **Cost:** one NAR pass costs about the same FLOPs as full KV-cached AR decoding at S=T=32. Wall-clock advantage is therefore not expected beyond a few refinement passes, and must be measured.

**Datasets (methodology draft):**
- **Primary:** QQP duplicate pairs, used for paraphrase. Graph-component splits to prevent question leakage. License: Quora ToS, unverified.
- **Secondary:** WikiAuto → ASSET for simplification (license sources conflict: CC BY-NC vs CC-BY-SA); CommonGen for constrained generation (MIT).
- **Debug:** synthetic copy/reverse/sort.
- Every condition is run both with and without AR sequence-level distillation. The AR teacher stays a separate model.

### Open items requiring review
1. Independent review of the three drafts (reviewer agent) before Stage 2 is closed.
2. Confirm dataset licenses are acceptable for this project (research use only; no redistribution).
3. Decide whether AR sequence-level distillation is allowed as a data step. It is standard in NAT literature, and inference stays AR-free.

### Independent review (source: `docs/reviews/stage0_review.md`)

**Verdicts:** architecture draft *accept with required changes*; methodology draft **rejected (v1.0)**; literature review *accept with required changes*.

**What was verified:**
- Every parameter count in the architecture doc was rebuilt in torch.nn and matched exactly. The one error: shared-weight Config 3 is −22.1% at 4 encoder layers, not the stated −24%.
- "One NAR pass ≈ full cached AR decoding" was confirmed: 0.408 vs 0.406 GFLOPs.
- No refinement off-by-one, no gold-target leakage into inference, no hidden AR dependency.
- 10/10 spot-checked citations exist. Two corrections are needed: [70] has a wrong author list; [71]'s venue is INLG 2026.

**Blockers (must be fixed before Stage 3 experiments are planned):**
- **B1, infeasible budget:** at the measured ~900 tok/s, the plan is ~190 runs ≈ 310 CPU-hours. A 100-minute cap allows ~1.3k optimiser steps, so the 1k-step warmup would end at 76% of training.
- **B2, gameable scoring:** the tournament score lets fast, poor models win (rank-based, 35% weight on speed/size, no quality floor). The source-similarity term rewards copying the input, and slot 8 is circular.

**Major findings:**
- **M3:** the QQP split iterates in key order, so test fills with lexicographically early questions.
- **M4:** the two docs use incompatible parameter-matching rules.
- **M5:** the AR baseline is treated unfairly: no KV-cache requirement, beam cost counted in latency, raw vs KD data.
- **M6:** NAR checkpoint selection uses the same validation subset that the tournament scores.
- **M7:** cross-K/V recomputation in Configs 2/4 and the beam multipliers are missing from the FLOP table.
- **M8:** the hypotheses have no compute budget and do not test the literature's open questions.
- **M9:** a fixed token budget combined with a wall-clock cap gives heavier models fewer tokens.
- **M10:** the GLAT/CTC baselines and a deep-encoder/shallow-decoder AR baseline are missing.

**Status:** Stage 0 is complete. The Stage 1/2 drafts are **not accepted** until methodology v1.1 and architecture v0.2 address B1, B2 and M3–M10, and the reviewer re-checks them.

---

## 2026-12-30: Stage 0 pushed; scope narrowed

- Commit `e47e7a4` was checked before pushing: clean tree, no secrets (pattern scan), largest file 61 KB. Pushed to `origin/develop`, the remote's only branch and therefore GitHub's default. `main` will be created from the first reviewed milestone.
- **Revised directive:** active work is Branch A (CEPR-Net) only. Branches B and C, multimodal work and SLM merging are suspended.
- **Active roadmap:**

| Stage | Content |
|---|---|
| 1 | Revise the design and experiment plan per the reviewer findings |
| 2 | Reviewer approval |
| 3 | Minimal implementation |
| 4 | Unit, gradient and overfit tests |
| 5 | Four baselines |
| 6 | Initial controlled experiments |
| 7 | Decoder configurations |
| 8 | Ablations A–H |
| 9 | Independent validation |

- **Binding Stage-1 decisions** are in `docs/stage1_decisions.md` (D1–D8): one parameter-matching rule (±3%, FFN width only), the fair AR protocol (KV cache, greedy main row), the disagreement definitions and their validation, permissive-license-only data with hash-based splits, val_select/val_eval separation, fixed token budgets planned at the measured throughput, and no composite score.
- **Stage 1 revisions in progress:** architecture v0.2, methodology v1.1, focused literature update.

---

## 2026-12-30: Stages 1–2 complete (design revised; reviewer gate passed with conditions)

**Stage 1 deliverables**

| Document | Version | Commits |
|---|---|---|
| `docs/stage1_decisions.md` | D1–D9 binding decisions | f5733af, e8ac8c0 |
| `docs/literature_review.md` | 173 papers; §9 focused on the four CEPR-Net components | 03ede36 |
| `docs/mathematical_architecture.md` | v0.2.1 | e8ac8c0, 34c31cf |
| `docs/experimental_methodology.md` | v1.1.1 | b22c1f4, 34c31cf |

Key design facts (to be verified by tests in Stages 3–4):
- **Reference CEPR-Net:** 6,767,177 params. 3 encoder layers, d=256, h=4, encoder FFN 768, A2(i) learned depth aggregation (9 params, identity init), K=2 branches × 2 decoder blocks, mean-of-probabilities fusion, per-branch CE (w_k = 1/K, ε = 0.1, λ_len = 0.1), V=4096, S_max = T_max = 64.
- **Analytic FLOPs at S=T=32 (GFLOPs per sentence):** AR greedy with KV cache 0.446; CEPR I=1 0.508 (1.14× AR); I=4 1.341 (3.01×); Mask-Predict I=4 1.171. *A wall-clock speed advantage over AR is not expected beyond I≈1–2; this is analytic and still has to be measured.*
- **Dataset:** E2E NLG, CC BY-SA 4.0 (authors' README, pinned commit ab0d967). Official train/dev/test; dev hash-split by canonical MR into val_select (200 MRs) and val_eval (347 MRs).
- **Budget:** 53.9 CPU-h for Stages 5–8 (6M tokens/run), plus about 6 h contingency.
- **Literature novelty verdict:** components 1–3 are not novel. Component 4 is novel only as a controlled empirical comparison: no prior work uses disagreement among jointly trained peer branches to choose re-mask positions (closest: DualDiffusion, CORE, Token-Critic/RemeDi).

**Stage 2 review** (`docs/reviews/stage2_review.md`, by a fresh reviewer agent)

- **Verdict:** APPROVE WITH CONDITIONS. No blockers.
- **Stage-0 findings:** 19 fixed, 4 partially fixed, 0 not fixed.
- **Parameter counts:** all 8 models rebuilt independently and matched exactly.
- **Independently checked:** the E2E license; split integrity (no MR overlap, references grouped); no test leakage; AR fairness.
- **Reviewer's own measurement:** FLOP-based throughput scaling is about 9% optimistic (×1.27 measured vs ×1.40 predicted). Run-to-run noise is up to 20%.

Conditions (tracked; implementation may begin):

| # | Condition | Due |
|---|---|---|
| C1 | Replace the single-reference positional token-error label with a multi-reference alignment (TER-style) label. Add a label-free collapse criterion. Pilot it. (MJ1: two human references of the same MR disagree at 91% of word positions.) | Docs before R02; pilot in Stage 4 |
| C2 | Policy-neutral checkpoint selection for CEPR, or repeat tests #7–8 on a checkpoint selected under (b) | Before Stage 5 |
| C3 | One set of decision rules (methodology only), with the decoder stated for each and one primary contrast per claim (or a larger Holm family) | Before Stage 5 |
| C4 | Sustained throughput measured on the real pipeline (≥10 min × 3), then re-cost the plan | Stage 4 |
| C5 | H_div displaces R17 if collapse fires; move R18 up or make test #2 conditional | Before Stage 5 |
| C6 | Unit tests and fixes for: label smoothing with −inf logits (infinite loss, confirmed by the reviewer); canvas padding mask; numerically stable JSD | Stage 3 |

---

## 2026-12-30: Stage 3, minimal CEPR-Net implementation (branch `feature/stage3-cepr-core`)

**Implemented** (commits c48318a, 93a6ac7):

| Component | Files |
|---|---|
| Serial pre-LN encoder + A2(i) learned depth aggregation (identity init, 9 params) | `src/models/encoders/serial.py` |
| Attention (key-padding convention True = pad; cacheable cross K/V) | `src/models/attention/mha.py` |
| K independent parallel decoder branches (bidirectional, own final LN) | `src/models/decoders/branch.py` |
| Full model: tied restricted head over V° = ids [6, V); length head; canvas conventions | `src/models/architectures/cepr.py` |
| D4 signals (relative-form JSD, κ, entropies, argmax disagreement) | `src/models/refinement/signals.py` |
| Mask-Predict-schedule refinement (fixed I; jsd / confidence / random / combined policies; per-pass traces) | `src/models/refinement/refine.py` |
| Canonical loss (per-branch smoothed CE over V°, w_k = 1/K, ε = 0.1, λ_len = 0.1); CMLM masking | `src/training/` |
| E2E pipeline (pinned commit, SHA-256 checked), hash splits, MinHash leakage filter, byte-level BPE, synthetic tasks | `src/data/` (implementation agent) |

**Canvas conventions** (tested):
- NAR targets are EOS-free; canvas length T (training) or T̂ ∈ [1, 64] (inference).
- Positions ≥ length are PAD and masked as attention keys. They are never selected, scored or put into the loss.
- No special token can be emitted, because the head only covers V°. An empty output is impossible.

**Tests:** 104 passed, 0 failed, 0 skipped with `REQUIRE_DATA=1`. Logs: `experiments/logs/stage3_pytest.txt` and `experiments/logs/stage3_mutation_check.txt`.

**Bugs A/B/C:**
- **A:** fixed by construction (logits sliced to V°, never −inf masked).
- **B:** fixed. Padding invariance is exact (reviewer: 0.0), and batch composition changes outputs by 8e-15.
- **C:** fixed. Finite values and gradients everywhere; JSD is exactly 0 for identical branches after review fix MJ1. See `experiments/reports/numerics_stage3.json`.

**Stage-3 independent review** (`docs/reviews/stage3_review.md`): APPROVE WITH CONDITIONS, no blockers.
- **Independently verified by the reviewer:** parameter counts; finite-difference gradient checks (worst relative error 4.2e-4, at the noise floor); `generate` equal to an uncached one-sentence reimplementation (0 mismatches in 600 cases); splits and tokenizer reproduced exactly from the raw CSVs.
- **MJ1 (JSD not exactly 0):** fixed with the relative (log1p/expm1) form, giving 100% exact zeros for K=2,3,4.
- **MJ2 (vocabulary not tied to the tokenizer):** fixed (see the deviation below).
- **MJ3 (five mutants surviving the suite):** fixed with new spec-pinning tests. All five mutants (M15, M16, M17, M27, M28) are now killed.
- **Minors m1–m6 and m10:** fixed.

### Deviations (logged, not silent)

| # | Deviation | Reason | Status |
|---|---|---|---|
| DV1 | **E2E models use V = V_real = 3845, not 4096.** The reference count becomes **6,702,670** (was 6,767,177). Every tied-head model shifts by exactly −64,507 (= 251 × 257), so the D2 matching is unchanged. | The trained byte-level BPE stops at 3845 entries on this small-domain corpus. METH §3 requires recomputing the reference with V_real. Stage-3 review MJ2 required tying V to the tokenizer before any E2E run (phantom ids took label-smoothing mass and decoded silently to ''). | Counts pinned in `tests/test_spec_pinning.py`. To be confirmed by the Stage-4 reviewer. |
| DV2 | MinHash removal: any LSH candidate with exact Jaccard ≥ 0.9 is removed (306 train rows), not only those whose estimate is also ≥ 0.9 (170) | A conservative superset, consistent with "no tolerance" | Accepted by the Stage-3 reviewer |
| DV3 | The tokenizer corpus contains each distinct MR once (not once per reference) | Prevents about 8× MR repetition from dominating the merges. The reviewer reproduced the vocabulary exactly from train only. | Accepted by the Stage-3 reviewer |
| DV4 | The JSD implementation uses the relative log1p/expm1 form instead of H(p̄) − mean H(p_k) | Mathematically identical; needed for exact zeros and small-value precision | Required by Stage-3 review MJ1 |

---

## 2026-12-30: Stage 4, training mechanics and tiny-dataset overfitting (branch `feature/stage3-cepr-core`)

All runs: CPU only, fp32, 8 threads, reference CEPR-Net at V = 3845 (**6,702,670 params**, DV1), canonical loss (ε = 0.1, λ_len = 0.1), AdamW (0.9, 0.98), lr 5e-4, linear warmup 10% then constant, wd 0.01, clip 1.0, uniform CMLM masking, seed 0. One reference per MR (deterministic SHA-1 subset of train), so exact match and position-wise errors are well defined. No diversity regulariser.

**Successful tests ≠ successful learning.** The test suite (110 passed, `experiments/logs/stage4_pytest.txt`) shows the code does what the spec says. The runs below show the model can *fit* a tiny training set. Nothing here shows generalisation or that disagreement-guided refinement helps.

### Experiment A: single batch (`S4A_single_batch_seed0`, 32 examples, 400 steps)
- Commit 93a6ac7. `dirty: True` only because `docs/research_log.md` was edited during the run; the code was the committed code.
- 461 s, peak RSS 959 MB, median 1,422 tok/s.
- **Exact match 1.0** (BLEU 100, length accuracy 1.0) for every policy (jsd, confidence, random) at I ∈ {1, 2, 4, 8}, from step 200. Final loss 1.180, which is the label-smoothing floor.
- Gradients finite at every step; 44% of steps clipped (grad norm > 1; max 3.86).
- Final: JSD mean 0.0026, argmax disagreement 0, CKA(branch 0, branch 1) 0.81. Disagreement peaked mid-training (0.298 at step 100).
- Held-out sanity (val_select, 64 MRs; not a result): BLEU 6.9, length accuracy 0.078.

### Experiment B: 128 examples (`S4B_tiny128_seed0`, 1,200 steps)
- Commit b56ad44 (clean). 1,708 s, peak RSS 2,013 MB (see DV5), median 1,396 tok/s.

| Step | Loss | Exact match I=1 | Exact match I=4 (jsd) | BLEU I=4 |
|---|---|---|---|---|
| 100 | 5.463 | 0 | 0 | 0.3 |
| 300 | 3.487 | – | – | 12.4 |
| 400 | 2.504 | 0.031 | 0.008 | 47.6 |
| 500 | 1.743 | 0.664 | 0.602 | 93.6 |
| 600 | 1.380 | 0.961 | 0.977 | 99.7 |
| 1200 | 1.216 | 1.0 | 1.0 | 100 |

- Final: **exact match 1.0 for every policy and I**. Branch losses 1.217 / 1.216; length loss 0.0016.
- Gradients finite at every step; 62% of steps clipped (max 4.0). Per-branch gradient-norm ratio median 0.999.
- A2 mix weights at the end: (0.023, 0.026, 0.023, 0.928). The model stays close to the identity init (last layer).
- Held-out sanity: BLEU 9.9, length accuracy 0.062. The model memorises; it does not generalise. This is expected at 128 examples.

### Branch-collapse monitoring (oracle length, pass 0 on the training set)

| Step | Fused acc | Oracle acc (either branch right) | JSD on errors / on correct | Argmax disagreement on errors | CKA |
|---|---|---|---|---|---|
| 100 | 0.107 | – | 0.003 / 0.004 | 0.297 | 0.941 |
| 300 | 0.367 | 0.424 | 0.027 / 0.023 | 0.379 | 0.903 |
| 400 | 0.734 | 0.797 | 0.070 / 0.050 | 0.509 | 0.817 |
| 500 | 0.977 | 0.989 | 0.093 / 0.048 | 0.614 | 0.757 |
| 600 | 0.998 | – | 0.165 / 0.025 | 0.800 | 0.715 |
| 1200 | 1.0 | 1.0 | – / 0.0066 | – | 0.693 |

- **No collapse observed** in this regime. CKA *fell* during training (0.94 → 0.69). Once the model was partly trained (steps 400–600), JSD was higher on errors than on correct positions, and the branches disagreed in argmax on 51–80% of errors.
- When both branches were wrong, they chose the same wrong token 64–100% of the time (`both_wrong_same_token`). Disagreement therefore misses many shared errors.
- At convergence both branches agree on everything (they are fitting the same 128 targets), so JSD → 0. Collapse can only be judged meaningfully on a non-memorised regime (Stage 5+).
- Per the directive, no diversity regularisation was added.

### Experiment C: does refinement improve or just change tokens? (I = 4, oracle length, train set)

| Step | Policy | Token acc pass 0 → final | Repaired (wrong→right) | Damaged (right→wrong) |
|---|---|---|---|---|
| 300 | random | 0.367 → 0.362 | – | – |
| 400 | jsd | 0.734 → 0.742 | 184 | 161 |
| 400 | confidence | 0.734 → 0.750 | 256 | 209 |
| 400 | random | 0.734 → 0.747 | 174 | 136 |
| 500 | jsd | 0.977 → 0.974 | 31 | 38 |
| 500 | confidence | 0.977 → 0.980 | – | – |
| 500 | random | 0.977 → 0.982 | – | – |

- Refinement mostly **changes** tokens. It repairs about as many as it damages, and net gains are ≤ 1.6 points.
- On this tiny training set, **JSD-guided selection was not better than confidence or random selection** (slightly negative at step 500).
- This is a single-seed, train-set, single-reference measurement on a memorising model. It is a mechanics check, not a test of the hypothesis. It is recorded as a negative early signal.

### Reproducibility
- Two 100-step reruns of the Experiment B config at commit 0cb0eaf (`S4B_tiny128_seed0_repro1/2`).
- **0 mismatches** in every non-timing per-step field (loss, branch losses, gradient norms, A2 α, learning rate, masked counts).
- The summaries (generation, trajectories, collapse statistics, samples, held-out) are identical apart from `exp_id`.
- The step-1 loss (8.713674) equals that of the original Experiment B run.

### Throughput (Stage-2 C4, partial)
- Experiment B steady state, measured over its 28.5 min of training (per-step tok/s in thirds of the run): medians 1,417 / 1,379 / 1,395 tok/s (p10 ≈ 1,170–1,270).
- This is above the Stage-0 synthetic benchmark (708–902 tok/s for an 11.5M model), as expected for a 6.7M model.
- It is one run of about 28 min. The "≥10 min × 3" requirement and the budget re-costing are **not yet done**.

### C1 pilot: positional vs multi-reference alignment labels (`C1_label_pilot`, val_select only)
- **Model-free:** every human reference of 200 val_select MRs (1,557 hypotheses, 39,976 tokens) was labelled against the *other* references of its MR.
  - The positional label marks **91.7%** of tokens as errors, which reproduces Stage-2 MJ1.
  - The alignment label (`src/evaluation/error_labels.py`: Levenshtein, closest reference, maximal matches, no shifts) marks **46.7%**. Mean TER (no shifts) is 0.64.
- **Finding:** the alignment label halves the spurious error rate. It still labels about half of a fluent human reference as wrong, because E2E references differ in structure, not just wording. **It is not yet a clean error label.**
- Options for the reviewer and decision-maker:
  - add TER block shifts;
  - a slot-value (semantic) error label for MR attribute tokens;
  - validate the disagreement signal on a synthetic task with a unique correct output (`src/data/synthetic.py`).
- **Memoriser checkpoint** (S4B on val_select, I = 4, jsd): alignment error rate 65%. AUROC for predicting alignment errors: JSD 0.65, κ 0.68. This exercises the pipeline only and is not evidence.

### Deviations (continued)

| # | Deviation | Reason | Status |
|---|---|---|---|
| DV5 | `generate` computes the head and D4 signals in chunks of 512 selected positions (`_pass_outputs`). | Experiment B peaked at 2,013 MB. Profiling traced it to unchunked (K, N, V°) signal temporaries: about 350 MB per pass, RSS growing 0.55 → 1.7 GB over 4 passes. The change affects memory only. On the S4B checkpoint, 32 configs gave 0 token/argmax mismatches, max \|ΔJSD\| 2.8e-7, and peak 700 MB vs 1,785 MB. New test: `test_position_chunking_changes_memory_only`. Evidence: `experiments/logs/stage4_memory_fix.txt`. | For Stage-4 review. `branch_collapse_stats` is still unchunked (about 640 MB at N = 3001), and the reproducibility runs peaked at 1.4–1.5 GB. |
