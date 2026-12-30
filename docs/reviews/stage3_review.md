# Stage 3 Independent Review: minimal CEPR-Net implementation

- **Reviewed:** branch `feature/stage3-cepr-core`, commit `c48318a`
- **Specification:** `docs/mathematical_architecture.md` v0.2.1 (§2–§7, §8.2–§8.3, §10), `docs/stage1_decisions.md`, conditions of `docs/reviews/stage2_review.md` (C6)
- **Environment:** torch 2.11.0+cpu, Python 3.11.9, CPU only
- **Reviewer scripts:** `C:\Users\Dell\AppData\Local\Temp\claude\s\871868518532\scratchpad\stage3_review\` (`r_numerics.py`, `r_gradcheck.py`, `r_gradflow.py`, `r_data.py`, `r_refine.py`, `r_masking.py`, `r_fixproto.py`, `mutate.sh`). I modified no repository file except this one.

## 1. Verdict

**APPROVE WITH CONDITIONS** for proceeding to Stage 4 (training mechanics and tiny-dataset overfitting).

- There are **no BLOCKERs.** The architecture, the parameter counts, gradient flow, masking and refinement logic match the specification. I verified each one independently, not by re-running the provided tests: a finite-difference check, a literal per-sentence reference implementation of §10.2 (0 mismatches in 600 cases), adversarial padding, and a full re-derivation of the data splits and the tokenizer.
- There are **three MAJORs.** Each one is a condition with a deadline (§9).
  - **MJ1:** Stage-2 condition C6 ("JSD exactly 0 for identical branches") is **not met**, and the test that should enforce it hides the failure with a 1e-6 tolerance.
  - **MJ2:** the model's vocabulary is not tied to the tokenizer (V_real = 3845 < 4096). This leaves 251 phantom output tokens that can be emitted and that decode silently to empty strings.
  - **MJ3:** five spec-critical mutants survive the test suite, including a JSD policy that silently reads the wrong score.
- **Successful tests are not successful learning.** Nothing in Stage 3 shows that the model learns anything beyond a 4-sentence, 150-step memorisation test. Stage 4 has to show that.

## 2. Test-suite run

`python -m pytest -q -p no:cacheprovider` from the repository root gives **85 passed, 0 failed** (with the E2E data present; `tests/test_data.py` skips the E2E-file tests when `data/` is absent).

## 3. Specification conformance (§2–§7, §10)

| Item | Spec | Code | Result |
|---|---|---|---|
| H_0 | Dropout(E[X]+P^src) | `cepr.py:76` | matches |
| Encoder block | pre-LN, u = x+MHA(LN x), H = u+FFN(LN u), GELU | `serial.py:29-32`, `mha.py:51-58` | matches. Extra residual and attention-probability dropout, as in the torch reference layers used for the counts (note only) |
| A2(i) input mix | x_l = Σ_{k<l} a_{l,k} H_k for l ≥ 2, init 1[k=l−1]; x_1 = H_0 | `serial.py:43-48, 59-64` | matches: sizes 2 and 3, one-hot on H_{l−1}; identity at init verified |
| Memory mix | M = LN_enc(Σ_{l=0..n} softmax(s)_l H_l), s = (0,0,0,4), **includes H_0** | `serial.py:49-51, 66-71` | matches. α_n = 0.9479 |
| Ablation A | x_l = H_{l−1}, M = LN_enc(H_n) | `serial.py:63-70` | matches |
| Length head | softmax(W m̄ + b) on the **masked** mean of M, classes 1..64, argmax clamped to [1, 64] | `cepr.py:78-89` | matches. Length logits are bit-identical under padding junk (§6) |
| Shared canvas | Z = Dropout(E[Y]+P^tgt), the same Z for every branch | `cepr.py:92-110` | matches. The Z dropout mask is therefore shared, so the first per-branch symmetry breaker is inside the blocks (note only) |
| Decoder block | bidirectional self-attention with canvas padding mask, cross-attention with source padding mask, FFN, pre-LN | `branch.py:31-35` | matches. No causal mask; reviewer test confirms position 0 depends on position T−1 |
| Per-branch final LN | LN_k | `branch.py:42, 52` | matches |
| Tied head, shared bias | ℓ = H̄ E^T + b_out, shared by all branches | `cepr.py:112-116` | matches |
| Restricted vocabulary V° | specials excluded | `cepr.py:115-116` (slicing rows 6..V−1) | equivalent to the −inf mask; no special can be emitted by construction |
| Fusion | p̄ = mean of probabilities | `signals.py:48-51` (logsumexp − log K) | matches (max error 4e-16 vs a float64 reference) |
| Per-branch CE | w_k = 1/K; ε = 0.1 spread over V° only; token-level mean; λ_len = 0.1; no fused loss | `losses.py:19-35` | matches. Checked against an explicit q^ls and by finite differences |
| Masking | n ~ U{1..T}, uniform n-subset of valid positions, one shared canvas | `masking.py:15-31` | matches. Empirical n distribution 0.252/0.247/0.251/0.251 for T = 4; position marginal uniform |
| Schedule | n_t = floor(T̂(I−t)/I) per row; row stops when n_t = 0 | `refine.py:149-152` | matches (reference implementation, 600 cases) |
| Stale scores | unselected positions keep their tokens, d, κ; age tracked | `refine.py:121-126` | matches |
| Tie-break | primary score, then lower c (higher κ), then lower index | `refine.py:49-60` | matches for policies (b) and (c). **Not** for (d) under ties: see m1 |
| Overwrite only selected positions | | `refine.py:122-126` | matches |
| Random policy (a) | seeded by (sentence id, t) | `refine.py:70-75` | matches only if the caller passes `sent_ids` (m2) |
| Cached cross-K/V | computed once | `refine.py:98`, `branch.py:44-47` | equals the uncached path. `generate` (cached) equals my uncached per-sentence reference exactly |

**Not implemented (out of the declared Stage-3 scope, `refine.py:2-3`):** policies (e), b-ent, b-mar and b-flip; adaptive and learned stopping; length beam ℓ = 3; and the §6.4 requirement to report the fraction of policy-(c) selections decided by the tie-break. None of these is needed for Stage 4. The tie-break fraction becomes important once MJ1 is fixed.

## 4. Parameter counts (independent formula vs the built module)

| Model | Built | Independent formula | ARCH §8.3 |
|---|---|---|---|
| Reference (A2(i), K=2×2) | 6,767,177 | 6,767,177 | 6,767,177 |
| A: no cross-encoder | 6,767,168 | 6,767,168 | 6,767,168 |
| C: K=1×4 | 6,766,665 | 6,766,665 | 6,766,665 |
| H: K=4×1 | 6,768,201 | 6,768,201 | 6,768,201 |
| H: K=3×1, d_ff = 1367 | 6,767,438 | 6,767,438 | 6,767,438 |
| Vanilla NAT / Mask-Predict | 6,766,656 | 6,766,656 | 6,766,656 |

No two parameters share storage in any configuration. **At V_real = 3845 the reference would be 6,702,670** (−251 × 257). See MJ2.

## 5. Gradient flow

- **Finite-difference check (float64, tiny config, d = 8, K = 2×2, A2 perturbed away from its init, variable source and target lengths including length 1).**
  - Central differences with h = 1e-6 on 867 entries across all 145 parameter tensors: worst relative error **4.2e-4**, at an entry whose gradient is 4e-8, which is at the finite-difference noise floor. Every other entry is far below that.
  - `torch.autograd.gradcheck` on the full loss as a function of {a_2, a_3, s, length-head W, branch-1 final-LN weight, encoder-0 W_q}: **pass.**
- **JSD and signals.** `gradcheck` of `generalized_jsd` and of `branch_signals` (jsd, u, a) with −inf entries (one branch, and all branches): **pass** for K = 2, 3, 4. The gradient of `pairwise_js` matches the closed form 0.5·log(p₁/m) through softmax to 1e-17.
- **Full-size reference, one real E2E batch (16 rows).**
  - Every parameter tensor has a non-zero, finite gradient. Encoder FFN gradient norms are 0.81 / 0.55 / 0.47 for layers 0 / 1 / 2.
  - The A2 a-weights get gradients of 3.1e-3 and 3.4e-3, and s gets 1.7e-4.
  - With the loss of branch 1 only, branch 0's gradient is exactly 0 and every branch-1 tensor's gradient is non-zero, so the branches get independent gradients.
- **Dead elements (expected, spec-conformant).** `out_bias[0:6]` and the embedding rows of PAD/UNK/BOS/EOS/SEP never receive gradient. That is 1,286 parameters (0.019%). The PAD row getting exactly zero gradient is positive evidence that padding never leaks into any used output.

## 6. Masking (Bug B): fixed

I checked all of the following in float64, with init_std 0.3 so that the distributions are peaked:
- **Adversarial padding.** Random tokens and MASK at every padded source and canvas slot, without re-PADding the canvas, so the attention mask itself is what is tested. Maximum change in valid logits: **0.0**. Maximum change in length logits: **0.0**.
- **Batch composition.** Six rows with source lengths 1..16 and target lengths 1..16, each decoded alone (trimmed) vs inside the batch: maximum difference **8.0e-15**. A single-token source with a T_max canvas, padded to width 16: **0.0**.
- **`forward_train`.** Per-token log-probabilities are invariant to padding junk: **0.0**.
- **`generate`.** Batch-invariant for the confidence, jsd and combined policies, and for random when `sent_ids` is given: 0/5 rows differ. Padding is never selected, and no special token is ever emitted.

## 7. Numerics (Bugs A and C)

- **Bug A: fixed.** The head slices V°, so the smoothing sum contains no −inf. The loss and its gradient are finite at logit scales up to 1e30, and the finite-difference check passes.
- **Bug C: fixed for NaN/inf, but C6 is not met (MJ1).**
  - No NaN or inf in any signal or gradient for −inf entries in one branch or in all branches, a one-hot branch, logits of ±3e38, or K = 3 and 4.
  - The entropy decomposition error is at most 3.6e-7.
  - Logits of +inf (a diverged model) produce NaN silently (m9).
- **The −1e30 floor is sound.** Over 50 random trials with up to 30% −inf entries, the floored signals differ from an unfloored float64 reference by at most **4.4e-16**. A forward value can change only for inputs below −1e30, whose exp is 0 either way. The floor is not representable in float16 (it becomes −inf); this is irrelevant here because the project runs in float32.

## 8. Findings

### MAJOR

**MJ1. C6 is not met: JSD is not exactly 0 for identical branches, and collapse cannot be seen through the noise.** `src/models/refinement/signals.py:48-51, 58-68`; `tests/test_numerics.py:25`.

*Reproduction* (`r_numerics.py`), with identical branch log-probabilities and V = 4090:

| Case | Rows with JSD exactly 0 | Maximum JSD |
|---|---|---|
| K = 2, logit scale 1 | 0.0% | 9.6e-8 |
| K = 2, logit scale 3 | 0.5% | 3.7e-8 |
| K = 4, logit scale 3 | 1.9% | 4.5e-8 |
| K = 2, logit scale 30 | 46% | 3.0e-8 |

- `numerics_stage3.json` shows the same thing: for the "identical" case at scale 1, JSD ranges from 4.0e-8 to 6.8e-8.
- **Consequence for collapse.** With two identical branches, the top-10 set chosen by policy (c) is decided by rounding noise. It is {6,8,9,11,12,13,14,15,16,19}, while κ selects {2,3,4,6,8,10,11,12,16,17}. ARCH §6.4 requires (c) to "degenerate to (b), and that must be visible". Instead, it degenerates to near-random.
- **Consequence for small disagreements.** For real disagreements below about 1e-6 nats, the float32 ranking is unreliable. The Spearman correlation with float64 truth is 0.61 at d ≈ 1e-7 and 0.01 at d ≈ 1e-9.
- **Why the test passes.** The test uses `d.abs() < 1e-6`, which passes over the violation.
- **Fix (prototype verified in `r_fixproto.py`).** Compute KL(p_k‖p̄) = −Σ_v p_k(v)·log mean_j exp(logp_j − logp_k). Evaluate the log-mean as `log1p(mean_j expm1(δ))` when max|δ| < 1, and as `logsumexp(δ) − log K` otherwise.
  - Result: **100% exact zeros** for identical branches at K = 2, 3, 4.
  - Median relative error vs float64 is 5.8e-5 at d ≈ 1e-9, against 43× for the current code, and 6e-7 at d ≈ 1e-5.
  - Alternatively, compute the signals in float64.
  - Either way, change the test to `(d == 0).all()`, add a gradcheck of the new form with −inf entries, and record the tie-break fraction of §6.4.
- **Deadline:** before any disagreement statistic or branch-collapse analysis is reported. The Stage-4 completion report asks for both (items 9 and 10).

**MJ2. The model vocabulary is not tied to the realised tokenizer: 251 phantom output tokens.** `src/models/config.py:28`; `src/data/tokenizer.py:91-93`.

*Reproduction:*
- V_real = 3845. No token id ≥ 3845 occurs in the training data; the maximum id is 3844.
- `CEPRConfig().vocab_size == 4096`, so ids 3845–4095 belong to V°.
- These ids absorb label-smoothing mass: 251/4090 of ε, so 0.61% of every target distribution goes to tokens that do not exist.
- They can be argmax at an untrained or weak position, and `E2ETokenizer.decode([4000]) == ''` silently. A NAR output would then lose a token with no error.
- They also spend 64,507 parameters (0.95%).
- METH §3 accepts V_real < 4096 only with the parameter reference recomputed using V_real.

*Fix:*
- Build E2E models with `vocab_size = tokenizer.vocab_size`.
- Assert `cfg.vocab_size == V_real` and `max(id) < cfg.vocab_size` when data is loaded.
- Make `decode` raise on ids ≥ V_real.
- Recompute and get reviewed the §8.3 table at V = 3845 (reference 6,702,670; every tied-head model shifts by the same −64,507).

*Deadline:* before any Stage-4 E2E run. The synthetic tasks (V = 70) are unaffected.

**MJ3. The test suite does not pin the canonical loss or the JSD policy's input; five mutants survive.** I ran the suite on mutated copies in the scratchpad (`mutate.sh`). Six of ten mutants were caught. The survivors pass all 85 tests (confirmed by explicit pass counts for M15 and M28):

| Mutant | Change |
|---|---|
| M15 | fused (mixture) loss in place of per-branch CE, which is the exact loss ARCH §6.7 forbids |
| M16 | default λ_len = 1.0 |
| M17 | default ε = 0 |
| M27 | random policy ignores the sentence id |
| M28 | the jsd policy stores and ranks by **aleatoric entropy** instead of JSD |

- `test_jsd_policy_selects_highest_disagreement_positions` (`tests/test_refine.py:111`) is **tautological**: it checks the selection against the score stored in the trace, which the mutant changes consistently.
- *Fix:*
  1. Test `cepr_loss` against a hand computation, `mean_k smoothed_nll(logp_k, y, 0.1).mean() + 0.1·L_len`, using the default arguments, and include a case where the per-branch and fused losses differ.
  2. Recompute JSD independently from `branch_logprobs` in a refinement test and compare it with `trace["jsd"]` and with the selected set.
  3. Test that random-policy selection for a sentence is the same at different batch positions when `sent_ids` is fixed.
- *Deadline:* before the first Stage-4 training run. These tests are cheap.

### MINOR

- **m1.** `refine.py:40-46` (`_norm_rank`). Ordinal ranks under ties give policy (d) a positional bias. With all scores tied, the combined score rises linearly from 0 to 1 with position, so the highest indices are re-masked first. This contradicts the §6.4 tie rule (lower index). *Fix:* use average or minimum ranks for ties, and leave tie resolution to `_select`.
- **m2.** `refine.py:91`. `sent_ids` defaults to the row index, so the random policy depends on batch position: 2/5 rows changed when decoded alone. *Fix:* require `sent_ids` when `policy == "random"`.
- **m3.** `refine.py:101-103, 139`; `signals.py:94`. `generate` fails on a float64 model because of hard-coded float32 buffers and `.float()`. *Fix:* allocate with `mem.dtype`.
- **m4.** `e2e.py:376`. The group-crossing assertion omits val_select~test and val_eval~test. I verified both are 0. *Fix:* assert every pair.
- **m5.** `signals.py:86-88`. κ = 1 − exp(max log p̄) is exactly 0 once the top probability rounds to 1. I observed this with a logit gap of 29–30. Confident positions then tie, and policy (b) breaks the ties leftwards. This conforms to the spec, but κ = Σ_{v≠ŷ} p̄_v (an exp of a logsumexp) keeps full resolution.
- **m6.** No finiteness guard: logits of +inf produce NaN signals, which flow into the sort. *Fix:* assert that `logp` is finite in `generate` and in the training step.
- **m7. Deviation: MinHash removal rule** (`e2e.py:225-226, 274-279`). Removal requires only exact Jaccard ≥ 0.9 among LSH candidates, so the MinHash estimate need not reach 0.9. This removes 306 rows, against 170 under the literal METH §2.3 rule. It is a conservative superset in line with "every near-duplicate removed". **Accept**, and log it as a METH deviation.
- **m8. Deviation: each distinct MR appears once in the tokenizer corpus** (`e2e.py:329-335`). I retrained the tokenizer from the reconstructed post-filter train split and reproduced the saved vocabulary **exactly**, which confirms it was trained on train only. With the literal corpus (MRs repeated per reference), V_real becomes 3835 and 574 vocabulary entries differ; the mean val_eval source length is unchanged at 28.35. **Accept** (it stops about 8× MR repetition from dominating the merges), and log it.
- **m9. Deviation: V_real = 3845 < 4096.** Accepted by METH §3, but this triggers MJ2.
- **m10.** The E2E-file tests skip silently without `data/` (`tests/test_data.py:19`). A clean clone therefore reports green without them. Make the skip loud in the Stage-4 run log, or add a `--require-data` flag.

## 9. Refinement and data: what I verified

- **Non-autoregressive.**
  - The number of branch calls is K × passes, independent of T̂: 16 for I = 8 at T̂ = 16 and at T̂ = 8.
  - Rows with T̂ = 1 stop after pass 0, because n_1 = 0, giving 2 calls.
  - There is no per-token loop, and the reviewer test confirms bidirectionality.
- **Reference implementation.** `generate` was compared with my literal per-sentence implementation: no batching, no K/V cache, probabilities and entropies computed directly in float64. Configurations: K = 2/3/4; policies (b) and (c); I = 1, 2, 3, 4, 8; source lengths 1..16; T̂ in {1, 2, 3, 4, 9, 16} and predicted lengths. Result: **0 token mismatches and 0 pass-count mismatches in 600 (row, policy, I) cases.**
- **Trace bookkeeping.** `selected`, `changed` (relative to the token before re-masking, false at pass 0) and `branch_argmax` (fresh at selected positions, −1 elsewhere) all match the reference. Deactivated rows are never selected again.
- **Data pipeline.**
  - val_select is exactly the 200 smallest salted-hash dev MRs, computed with an independent re-implementation of the hash.
  - val_eval is the remaining 347.
  - Dev and test rows equal the de-duplicated raw rows exactly, so test is untouched.
  - All six pairwise group overlaps are 0. There is no exact eval MR or reference string in train.
  - All files are in hash order. Specials are at ids 0–5.
  - Collate uses True = padding, which matches the model's convention.

## 10. Weakest tests

| Test | Weakness |
|---|---|
| `test_numerics.py:25` `test_jsd_identical_distributions_is_zero` | atol 1e-6 hides the C6 violation (MJ1) |
| `test_numerics.py:33` `test_jsd_nearly_identical_is_small_positive` | atol 1e-7 on values of about 1.2e-7 to 2.5e-7. `(d > 0).any()` would also pass for *identical* inputs because of the noise floor |
| `test_refine.py:111` `test_jsd_policy_selects_highest_disagreement_positions` | tautological; M28 survives |
| `test_refine.py:128` `test_random_policy_deterministic_by_seed` | does not test per-sentence seeding; M27 survives |
| `test_refine.py:22` `test_each_pass_is_one_parallel_forward_per_branch` | never varies the length, so it does not show length-independence |
| `test_masking.py:142` `test_length_prediction_clamped_and_never_empty` | the clamp cannot be reached (argmax + 1 is always in [1, T_max]), so it tests the class offset, not clamping |
| `test_model_architecture.py:129` `test_a2_weights_train_and_stay_stable` | checks only that `s` moved, not `a`; "stable" means only "finite" |
| `test_numerics.py:72` `test_entropy_decomposition_holds` | atol 1e-4, while the observed error is at most 2e-6 |
| `test_masking.py:50` `test_batch_composition_invariance_variable_lengths` | one row and one policy only |
| *(none)* | no test of `cepr_loss` structure or its constants (M15–M17 survive) |

## 11. Conditions of approval

| # | Condition | Deadline |
|---|---|---|
| S3-C1 | MJ1: exact-zero JSD for identical branches (the relative log1p/expm1 form, or float64 signals); the C6 test tightened to `== 0`; gradcheck of the new form; tie-break fraction recorded | Before any Stage-4 disagreement or collapse statistic is reported |
| S3-C2 | MJ2: model V tied to V_real for E2E; id and decode assertions; §8.3 counts recomputed at V = 3845 and reviewed | Before any Stage-4 E2E run |
| S3-C3 | MJ3: tests that kill M15, M16, M17, M27 and M28 | Before the first Stage-4 training run |
| S3-C4 | m1, m2 fixed; m7–m9 logged as deviations | Before Stage 6 policy comparisons (m1, m2); at the next METH amendment (m7–m9) |

**Status of the named bugs:**
- **Bug A** (label smoothing with blocked tokens): **fixed.**
- **Bug B** (padding contamination): **fixed.**
- **Bug C** (JSD numerics): **fixed for NaN/inf and for gradients; C6 "exactly 0" not met (MJ1).**
