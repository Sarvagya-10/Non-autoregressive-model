# Stage 4 Independent Review: training mechanics, tiny-dataset overfitting, DV5, C1 pilot

- **Reviewed:** branch `feature/stage3-cepr-core`, HEAD `99f9910` (Stage 3 `c48318a`/`93a6ac7` plus Stage 4 `b56ad44`, `0cb0eaf`, `99f9910`)
- **Specification:** `docs/mathematical_architecture.md` v0.2.1, `docs/experimental_methodology.md` v1.1.1, `docs/reviews/stage2_review.md` (C1–C6), `docs/reviews/stage3_review.md`
- **Environment:** Windows 11, Python 3.11, torch CPU, fp32 (float64 only in reviewer reference checks), 8 threads at most, one Python process at a time
- **Reviewer scripts** (outside the repo): `C:\Users\Dell\AppData\Local\Temp\claude\s\871868518532\scratchpad\review4\` (`m1.py`, `m2.py`, `r_ckpt.py`, `r_refgen.py`, `r_trainrep.py`, `r_logtab.py`, `r_kchunk.py`, `r_c1.py`, `mutate.py`, `mutate2.py`, and the `mut/` scratch copy used for mutation testing). Their JSON outputs are in the same folder.
- **Repository changes:** I created this file and nothing else. I did not run the suggested `--exp-suffix _review` rerun, so there are no `_review` artefacts to delete. Instead I re-ran the logged training steps in a scratch script that writes nothing to the repo (§3.6). `git status --short` is clean apart from this file.

## 1. Verdict

**APPROVE WITH CONDITIONS** for merging the Stage 3+4 implementation into `develop`.

- **No BLOCKERs.** The headline Stage-4 claims hold up under independent re-measurement:
  - **The logged training curves are what the code produces.** The first 25 steps of both S4A and S4B, recomputed with the original lr schedule, match `metrics.jsonl` bit for bit: loss, total and encoder gradient norms, and masked-token counts.
  - **Exact match is 1.0** for every policy (jsd, confidence, random, and combined, which was not logged) and every I ∈ {1, 2, 4, 8}, regenerated from both checkpoints on the same deterministic subsets. I checked it both as token equality and as string equality.
  - **The collapse statistics are correct.** I recomputed them in float64 with my own code and they match `summary.json` (|ΔJSD mean| about 2e-10; CKA, accuracies and disagreement are identical).
  - **`generate()` after DV5 equals a literal per-sentence reference implementation of ARCH §10.2.** That reference is uncached and unchunked and uses absolute-form JSD and κ = 1 − max p̄. Result: 0 token and 0 selection mismatches over 64 configurations (4 policies × I ∈ {1, 2, 4, 8} × chunk ∈ {512, 5} × 2 input sets, 48 sentences each).
- **Four MAJORs.** Two are cheap and must be fixed before the merge (MJ1, MJ2). Two carry forward and must be closed before Stage 5 starts (MJ3, MJ4).
  - **MJ1:** a spec-critical test gap. `generate()` could emit branch 0's argmax instead of the fused argmax, or use branch 0's confidence as κ, and all 81 model tests still pass.
  - **MJ2:** the research log's Experiment C table is selective, and its "negative early signal" reading is not supported by the full data.
  - **MJ3:** Stage-2 condition C1 is still open. The pilot shows the alignment label marks 46.7% of human-reference tokens as errors, and the ARCH/METH amendment has not been made.
  - **MJ4:** Stage-2 condition C4 (sustained throughput measurement, ≥ 10 min × 3 per model type, and the re-costing) was due at the end of Stage 4 and has not been done.
- **Tests pass ≠ the model learns ≠ the hypothesis is supported.**
  - **Tests pass:** 110 passed (§3.10).
  - **The model learns, in the narrow sense of fitting 32 and 128 training pairs exactly:** verified.
  - **The model generalises:** no. Held-out sanity BLEU is 6.9 and 9.9; this is expected and correctly labelled.
  - **Disagreement-guided refinement helps:** nothing in Stage 4 bears on this. Every refinement trajectory is train-set, single-seed and oracle-length, measured on a model that is memorising, and the ordering of policies changes from one evaluation step to the next (MJ2).

## 2. Findings

### MAJOR

**MJ1: the fused prediction and κ inside `generate()` are not pinned by any test, so spec-critical mutants survive the whole suite.**
- **Where:** `src/models/refinement/refine.py:83-110` (`_pass_outputs`), consumed at `refine.py:160-162`. The relevant tests are `tests/test_refine.py:170-190` and `tests/test_spec_pinning.py:66-96`.
- **Evidence.** I ran mutants in a scratch copy (`mutate.py`, `mutate2.py`) against `test_masking`, `test_numerics`, `test_model_architecture`, `test_training`, `test_refine`, `test_spec_pinning` and `test_diagnostics`:

  ```
  M4_yhat_from_branch0  (out["yhat"][-1] = logp[0].argmax(-1))           : SURVIVED | 81 passed, 1 skipped
  M5_kappa_from_branch0 (out["kappa"][-1] = 1 - logp[0].max(-1).values.exp()): SURVIVED | 81 passed, 1 skipped
  ```

  - M4 replaces mean-of-probabilities fusion (ARCH §4.3) with a single branch's output.
  - M5 corrupts the confidence control (policy b, the Mask-Predict control of D4) and the κ tie-break of every policy.
  - The only test that recomputes a signal outside `generate()` covers JSD alone (`test_jsd_policy_uses_independently_recomputed_jsd`).
  - DV5 restructured exactly this code path. Its new test compares chunked output with unchunked output **of the same function**, so it cannot catch a bug that does not depend on the chunk size (see §3.8).
- **Required fix (before merge):** add a test that recomputes, outside `generate()`, the pass-0 log-probabilities (as in `test_spec_pinning.py:76-84`) and asserts all of the following:
  1. `trace[0]["tokens"]` at valid positions equals `argmax_v mean_k p_k(v) + NUM_SPECIALS`;
  2. `trace[0]["kappa"]` equals `1 − max_v p̄(v)`, to rtol 1e-4;
  3. the pass-1 selection under `policy="confidence"` equals the top-n_1 by the independently computed κ;
  4. `trace[0]["argmax_disagreement"]` equals the independent pairwise argmax disagreement. This also closes m6.

  Then re-run the M4 and M5 mutants and record that they are killed.

**MJ2: the Experiment C table in the research log is selective, and its interpretation is not supported.**
- **Where:** `docs/research_log.md:260-274`.
- **Evidence.** `r_logtab.py` reads the raw `traj_*_I4` fields of `experiments/results/S4B_tiny128_seed0/metrics.jsonl`. Net token-accuracy change from pass 0 to final (I = 4, oracle length, N = 3001 train positions):

  | step | jsd | confidence | random | best |
  |---|---|---|---|---|
  | 100 | +0.33 pt | +0.53 | +0.27 | conf |
  | 200 | +0.17 | +0.33 | +0.07 | conf |
  | 300 | **+0.60** | +0.30 | −0.53 | **jsd** |
  | 400 | +0.77 | +1.57 | +1.27 | conf |
  | 500 | −0.23 | +0.30 | +0.50 | random |

  - **What the log table omits:** steps 100 and 200 entirely, and the jsd and confidence rows at step 300. At step 300 JSD was the best policy. The log shows only the step-300 random row, which is the only negative one there.
  - **What the full data says:**
    - JSD beat random at 3 of 5 evaluations and confidence at 1 of 5.
    - Every difference is at most 1 point, i.e. at most about 30 tokens out of 3001.
    - There is one seed and no confidence interval, and the data are training-set errors of an under-fitted model.
  - **Which claims are wrong:**
    - "JSD-guided selection was not better than confidence or random" is wrong against random.
    - "recorded as a negative early signal" is an over-reading: these data are not a signal in either direction.
  - **Which numbers are right:** every number that *is* in the log table matches the raw metrics. The repaired and damaged accounting satisfies Δacc = (repaired − damaged)/N at every pass (0 violations).
- **Required fix (before merge):**
  - Replace the table with the full 5-step × 3-policy table, including repaired, damaged and changed counts.
  - Replace the conclusion with: "no consistent ordering; confidence ≥ JSD at 4/5 evaluations by ≤ 0.8 pt; JSD > random at 3/5; single seed, train set, memorising model: no evidence either way."

**MJ3: Stage-2 condition C1 is still open. The alignment label is not yet a valid error label, and the spec has not been amended.**
- **Where:** `src/evaluation/error_labels.py`, `experiments/results/C1_label_pilot/summary.json`, and ARCH §5.3, which still defines the positional oracle-length label. `git log` shows no change to ARCH or METH since `34c31cf`.
- **Evidence.** I recomputed the pilot with my own code (`r_c1.py`).
  - **Part (a), model-free:** positional label 0.91743 (positional error rate); alignment label 0.46698 (alignment error rate). Both are identical to the logged values.
  - **Meaning:** the label calls almost half of each fluent human reference wrong. That is most of the reason it cannot yet serve H_dis, the error head (§6.6) or the stop head.
  - **The implementation itself is correct** (§3.9).
- **Required fix (before Stage 5 / R02, per the C1 deadline):**
  - Choose and implement a label that passes the human-reference pilot. Candidates: TER shifts, a slot-level semantic label, or validation on a synthetic task with a unique correct output.
  - Amend ARCH §5.3, §6.6, §6.8 and METH accordingly.
  - Re-run the pilot and report its BAD rate on held-out human references.

  The research log already says this honestly ("It is not yet a clean error label"). This finding records that C1 is **not satisfied**, not that anything was misreported.

**MJ4: Stage-2 condition C4 (sustained throughput) missed its "End of Stage 4" deadline.**
- **Where:** `docs/reviews/stage2_review.md:222`; `docs/research_log.md:282-285`. METH §6 also requires Stage 4 to re-measure every model type (50 timed steps) and to re-cost the run matrix.
- **Evidence.** The only measurement is one 28.5-minute run of one model type. I reproduced its medians (1,417 / 1,379 / 1,395 tok/s) from `metrics.jsonl`. The log itself says "not yet done".
- **Required fix:** before any Stage-5 run, measure ≥ 10 min × 3 per model type at the frozen thread count, re-cost METH §6.4, and publish the cut line. The Stage 3+4 code can be merged without this, but Stage 4 cannot be declared closed.

### MINOR

- **m1: the reproducibility claim is weaker than it reads.**
  - **Where:** `docs/research_log.md:276-280`; the schedule is `experiments/scripts/stage4_overfit.py:59-61`, and `--steps` overrides the total.
  - **The 100-step reruns use a different schedule.** `lr_at` derives the warmup from the *total* steps, so the reruns warm up for 10 steps instead of 120. Their dynamics therefore differ from S4B after step 0 (S4B step-1 loss 8.7003 vs rerun 8.5709; rerun maximum gradient norm 114.4 vs 4.0).
  - **The "step-1 loss equals the original" check is trivial.** That loss is computed before any update.
  - **What is verified:** repro1 equals repro2 bit for bit (0/100 mismatching steps in every non-timing field; summaries equal apart from exp_id and timing, `m2.py`). Independently, my `r_trainrep.py` reproduces the first 25 steps of the **original** S4A and S4B bit for bit, so determinism does hold.
  - **Fix:** reword the log entry. Optionally add a `--schedule-steps` argument so that short reruns follow the original schedule.
- **m2: the label-smoothing floor is misstated.**
  - **Where:** `docs/research_log.md:222`, "Final loss 1.180, which is the label-smoothing floor".
  - **Evidence:** the floor is H(q_ls) = 1.1501 for ε = 0.1 and |V°| = 3839 (`m1.py`). S4A ends 0.03 above it, and S4B at 1.216.
  - **Fix:** "close to the floor (1.150)".
- **m3: "every policy … I ∈ {1, 2, 4, 8}, from step 200" is unsupported.**
  - **Where:** `docs/research_log.md:222`.
  - **Evidence:** during training only jsd at I ∈ {1, 4} was evaluated. The other policies and I values were evaluated only at the end.
  - **Fix:** reword.
- **m4: the pilot's "final" signals are mostly stale scores.**
  - **Where:** `experiments/scripts/c1_label_pilot.py:71-81`.
  - **Evidence:** 76.4% of the "final" JSD and κ values have age > 0, i.e. they were computed in an earlier pass. On fresh positions only, AUROC(JSD) is 0.526 and AUROC(κ) is 0.591, against 0.651 and 0.681 pooled. Part of that gap is range restriction, because the fresh positions are exactly the selected ones.
  - **Fix:** label the "final" row as "stored (mixed-age) scores" and report the age breakdown. ARCH §6.8 already prescribes pass 0 as the primary unit.
- **m5: tie-break between references.**
  - **Where:** `src/evaluation/error_labels.py:64`.
  - **The inconsistency:** among equally distant references the code takes the lowest index. Within one reference it maximises matches.
  - **Evidence:** choosing the reference with (min edits, then max matches) lowers the part (a) rate from 46.70% to 45.92%.
  - **Fix:** choose one rule and document it, preferably max matches for consistency.
- **m6: trace-only fields are unpinned.**
  - **Where:** `refine.py:106`, `refine.py:172-179`.
  - **Evidence:** mutants M3 (branch order swapped in `branch_argmax`) and M6 (`argmax_disagreement` set to 0 in the trace) survive. `argmax_disagreement` feeds `refinement_trajectory`'s `argmax_disagreement_selected`, which is logged.
  - **Fix:** covered by MJ1 item 4. Pin `branch_argmax` as well.
- **m7: `branch_collapse_stats` is unchunked.**
  - **Where:** `src/evaluation/diagnostics.py:29-39`.
  - **Evidence:** it uses about 640 MB at N = 3001 (implementer's profile). The §6.7 monitoring batch of 512 val_select sentences gives N ≈ 12k, so (K, N, V°) is about 390 MB in fp32 before the signal temporaries. That will not fit in the 1–3 GB free on this laptop.
  - **Fix:** route it through `_pass_outputs`-style chunking before Stage 5.
- **m8: spec diagnostics are still missing.**
  - **Missing:** the §6.4 fraction of policy-(c) selections decided by the tie-break (also flagged in the Stage-3 review); the §4.5 seed-null CKA; and §4.5 mode-mixing.
  - **Consequence:** "CKA fell (0.94 → 0.69)" has no null to compare against. Also, CKA first *rose*, to 0.959 at step 200 (raw metrics).
  - **Fix:** implement these before the Stage-5 collapse protocol.
- **m9: an unlogged deviation.**
  - **Where:** `stage4_overfit.py:61`.
  - **What:** constant lr after warmup, against METH's "linear decay to 0". It is reasonable for an overfitting run and is mentioned in the code and in the log prose, but it is not in the deviation table.
  - **Fix:** add a one-line DV entry stating that it applies to Stage-4 overfit runs only.
- **m10: DV5 is semantics-preserving only up to floating-point rounding.**
  - **Evidence:** chunking changes matmul blocking. The implementer measured |ΔJSD| ≤ 2.8e-7. My float64 runs gave 0 token and 0 selection mismatches.
  - **Consequence:** S4B's own evaluation numbers came from pre-DV5 code (`b56ad44`), so they are not bitwise re-derivable at HEAD. Equality of tokens is expected and observed.
  - **Fix:** add one sentence to DV5.

## 3. Statements on directive items 1–12

### 3.1 Training curves (item 1): sane, finite, consistent with the config and with the code
- **Read from metrics.jsonl (`m1.py`):**
  - Every step is finite in all four runs.
  - The loss decomposition holds: loss = token + 0.1 × length (max error 4.8e-7), and token = mean of the branch losses (4.8e-7).
  - The lr schedule matches `lr_at` exactly.
  - Total gradient norm ≥ the encoder and branch parts at every step.
  - Clipped fraction: 43.8% (S4A, max 3.86) and 61.8% (S4B, max 4.00).
  - Median branch gradient-norm ratio: 1.004 and 0.9985.
  - Final A2 α: (0.019, 0.019, 0.019, 0.943) and (0.023, 0.026, 0.023, 0.928).
- **Step-0 loss** of 8.71–8.74 ≈ ln 3839 + 0.1·ln 64 = 8.67, as expected at near-uniform init.
- **Recomputed (`r_trainrep.py`):** both runs reproduce the logged values bit for bit:

  ```
  S4A_single_batch_seed0 bit-exact steps 25/25, max |dloss| 0
  S4B_tiny128_seed0      bit-exact steps 25/25, max |dloss| 0
  ```

### 3.2 Overfitting results (item 2): verified from the checkpoints
- **Subset and checkpoint (`r_ckpt.py`):** `one_ref_per_mr(train, n, 0)` reproduces exactly the `examples` list in each `config.json` (32 and 128 distinct MRs). Both checkpoints load into `CEPRNet(CEPRConfig(vocab_size=3845))` (6,702,670 params).
- **Regeneration:** for jsd, confidence, random and combined at I ∈ {1, 2, 4, 8}, all of these hold for both runs: token-level exact match 1.0, string exact match 1.0, BLEU 100, length accuracy 1.0, and no special token emitted. They equal every logged value.
- **Metric code** (`diagnostics.py:76-90`):
  - String exact match compares `decode(hyp)` with the raw reference. `decode(encode(ref)) == ref` for 5,000/5,000 train references, so the comparison is well defined and cannot be inflated by lossy decoding.
  - `token_exact_match` additionally requires the length to be right.
  - BLEU is sacrebleu corpus BLEU (13a tokenisation).
  - Generation quality uses the **predicted** length.
  - I found no inflating bug.

### 3.3 Prediction samples (item 3)
- The 8 samples in each `summary.json` are faithful. My regeneration (jsd, I = 8, predicted length) reproduces every `final` string, and every `ref` matches the subset.
- Per-pass canvases are identical across passes, as expected for a memorised set.
- Held-out samples are fluent but wrong (memorisation), and they are labelled "not a result".

### 3.4 Numerical stability (item 4)
- **Losses and gradients:** finite throughout (§3.1).
- **JSD and κ:** my float64 absolute-form JSD and κ = 1 − max p̄ match the logged collapse statistics (JSD mean 0.006550659 vs 0.006550659; κ mean 0.04973916 vs 0.04973916).
- **Label smoothing:** spread over V° only, by construction (`losses.py:24`, head slicing at `cepr.py:112-116`). The test pins it.
- **Padding:** my per-sentence, unpadded reference generation equals the batched, padded `generate()` exactly (§3.8), so padding has no effect in practice.

### 3.5 Branch behaviour and collapse diagnostics (item 5)
- **Code review:**
  - The accounting in `branch_collapse_stats` (oracle accuracy = any branch correct; "on errors" means fused-error positions; `both_wrong_same_token`) and in `refinement_trajectory` (repaired = selected ∧ was wrong ∧ now right, damaged = the converse, changed = token differs ∧ selected) is correct.
  - `branch_collapse_stats` and `generation_quality` set `model.eval()` without restoring the mode. The training loop calls `model.train()` at the start of every step, so this is harmless.
- **Final collapse values** were independently recomputed (§1).
- **In-training values** (no intermediate checkpoints exist) were checked against the log table: every number in the log's collapse table matches `metrics.jsonl`.
- **Interpretation:**
  - "No collapse in this regime" is supported only in the weak sense that d^arg on fused errors was 0.30–0.80 (far above the 2% criterion). This is on the training set, and CKA has no seed-null (m8).
  - "Disagreement misses many shared errors" is supported: `both_wrong_same_token` was 0.64–1.00.
- **Experiment C:** see MJ2.

### 3.6 Reproducibility (item 6)
- Verified from the raw metrics: repro1 ≡ repro2 (`m2.py`).
- Verified by my own rerun of the original schedules: S4A and S4B first 25 steps, bit-exact (`r_trainrep.py`).
- The full 1,200-step S4B has **not** been reproduced end to end, by anyone. See m1 for the wording of the log entry.

### 3.7 DV1 (item 7): confirmed
- `E2ETokenizer.vocab_size` is 3845.
- The script ties V to it (`stage4_overfit.py:86-90` asserts `model V == tok.vocab_size`) and checks the maximum id.
- Parameter counts: `CEPRNet(CEPRConfig(vocab_size=3845)).num_parameters()` = **6,702,670**, and at V = 4096 it is **6,767,177**. The difference is 64,507 = 251 × 257.

### 3.8 DV5 (item 8): semantics-preserving to floating-point rounding; the test catches chunking bugs but not chunk-independent ones
- **Code:** `_pass_outputs` gathers `h[select]` in row-major order, slices `[i, i+chunk)` (the last partial chunk is handled by Python slicing), concatenates the per-position outputs along dim 0, and concatenates `branch_argmax` along dim 1 to give (K, N). In `generate`, `dense[:, s_r] = ...` scatters back in the same row-major order. This layout is correct for any K.
- **Measured:**
  - Real S4B checkpoint, float64: chunk 5 and chunk 512 vs a literal reference, on 48 val_select MRs at predicted length and on 48 train MRs at oracle length + 2, for 4 policies × 4 I values. Result: 0 token and 0 selection mismatches out of 1,137–1,187 tokens per configuration (`r_refgen.py`, 1,154 s).
  - Tiny models with K ∈ {1, 3, 4} and chunk sizes {1, 4, 6, 47, 48, 49} around N = 48: 0 mismatches in tokens, selections, `branch_argmax` (shape K checked), JSD and κ (`r_kchunk.py`).
- **Test strength (mutation, `mutate.py`):** chunk-order reversal (M1), a shifted last partial chunk (M2) and a corrupted later chunk (M7) are all **killed** by `test_position_chunking_changes_memory_only`. Chunk-independent errors (M3–M6) **survive** (MJ1, m6).

### 3.9 C1 label (item 9): the implementation is correct; the pilot computes what it claims
- **Optimality:** a brute-force enumeration of all alignments on 3,000 random cases (lengths 0–6, alphabet of size 3) shows that `_align_labels` always returns the minimum edit distance, a label vector belonging to an optimal alignment, and the maximal number of matches among minimum-edit alignments. 0 mismatches.
- **Backtrace and tie-break:** the backtrace is consistent with the forward recursion, and the deterministic tie order (diagonal, delete, insert) is as documented.
- **Recomputation:** both parts of the pilot reproduce exactly (part (b) 5,250 tokens; all eight AUROCs equal to about 1e-16).
- **AUROC direction:** `roc_auc_score(labels, scores)` with label 1 = error, and κ = 1 − max p̄ (`signals.py:290-295`), so a higher score means "more likely an error". The direction is correct.
- **Caveats:** stale "final" scores (m4) and the reference tie-break (m5).

### 3.10 Test suite (item 10)
- `REQUIRE_DATA=1 python -m pytest tests/ -p no:cacheprovider -q -W ignore::UserWarning -o addopts=""` gives **110 passed in 73.04 s**, 0 failed, 0 skipped. This matches `experiments/logs/stage4_pytest.txt`.
- The tests pass, but the suite has the gaps described in MJ1 and m6.

### 3.11 Repository hygiene (item 11): OK for a push
- **Largest tracked file:** `experiments/results/S4B_tiny128_seed0/metrics.jsonl`, 669 KB. 92 files are tracked, and `.git` is 1.3 MB.
- **Nothing large or sensitive is tracked:** no `.pt`, `.bin`, `.safetensors`, `.csv`, data or checkpoint files.
- **`.gitignore` covers checkpoints and data:** `git check-ignore` matches `checkpoints/*.pt` (via `*.pt`) and `data/` (via `/data/`).
- **No secrets:** a pattern scan for API keys, tokens and private keys found nothing.
- **No personal data in results:** the `environment` blocks in the result files contain no user name or path.
- **Clean tree:** `git status` shows only ignored files.

### 3.12 Other (item 12)
- **No test-split use:** the scripts reference only `train` and `val_select` (`c1_label_pilot.py` restricts `--split` to `val_select`).
- **Labelling:** held-out sanity and the C1 part (b) are labelled as non-results.
- **Leakage:** none found. Oracle length is used only for diagnostics, never for generation quality.
- **Spec deviations not in the log:** m9 (constant lr); also see m8.
- **Provenance:** S4A ran at `93a6ac7` with `dirty: True`, which the log attributes to the research log only. My bit-exact recomputation with HEAD training code supports that the training code was the committed code.

## 4. What I re-measured vs what I only read

**Independently re-measured (my own code or reruns):**
- 25-step training recomputation of S4A and S4B with the original schedule;
- all generation metrics from both checkpoints (4 policies × 4 I);
- the reference round-trip;
- final collapse statistics (float64);
- the literal §10.2 reference vs `generate()` after DV5 (64 configurations);
- K ∈ {1, 3, 4} chunk-boundary checks;
- mutation testing of `_pass_outputs` (7 mutants);
- brute-force optimality of the C1 alignment;
- C1 part (a) and part (b) recomputation, with fresh vs stale scores and the reference tie-break;
- parameter counts and V_real;
- repro1 vs repro2 diffing;
- loss-decomposition, lr, clipping and throughput statistics from the raw metrics;
- the test suite;
- the hygiene checks.

**Read or checked only for consistency (not re-measured):**
- in-training collapse and Experiment C values at steps 100–1100 (no intermediate checkpoints; checked against the log and for internal accounting consistency);
- the full 1,200-step S4B and 400-step S4A trajectories beyond step 25;
- peak RSS figures and the DV5 memory profile (`stage4_memory_fix.txt`);
- the held-out sanity numbers;
- S4A provenance beyond the code-equivalence argument.

## 5. Conditions

| ID | Condition | Deadline |
|---|---|---|
| MJ1 | Test pinning fused argmax, κ, confidence-policy selection and trace `argmax_disagreement` against an outside-`generate()` recomputation; M4 and M5 killed | Before merge to `develop` |
| MJ2 | Full Experiment C table and corrected interpretation in `research_log.md` | Before merge to `develop` |
| MJ3 | C1: a validated error label plus the ARCH/METH amendment | Before Stage 5 / R02 |
| MJ4 | C4: sustained throughput ≥ 10 min × 3 per model type, re-costing, cut line | Before any Stage-5 run |
| m1–m10 | Log wording (m1–m3, m9, m10), pilot labelling (m4), tie-break decision (m5), trace tests (m6), chunked collapse stats (m7), missing §4.5/§6.4 diagnostics (m8) | m1–m6, m9, m10 with MJ1/MJ2; m7, m8 before Stage 5 |

## 6. Re-verification at `9a9148a` (fixes in `2dae793` and `9a9148a`)

**Verdict: APPROVED for merge into `develop`.** MJ3, MJ4, m7 and m8 are carried forward as Stage-5 preconditions. MJ1 and MJ2 are **closed**.

**What I re-checked.** I used the same constraints as before: one Python process at a time, no git state changes, no test split. The only repository change is this appended section. The scripts are in the same scratch folder: `mutate3.py` (my original mutants applied to a fresh copy of HEAD) and `r_c1b.py`.

| Item | Claim | Independent check | Status |
|---|---|---|---|
| MJ1 / m6 | `test_generate_emits_fused_argmax_and_fused_kappa` (K = 1, 2, 3) kills M3–M6 | I read the test (`tests/test_spec_pinning.py:189-245`). Against a float64 recomputation done outside `generate()` (p̄ = mean of softmaxes, κ = 1 − max p̄), it pins: pass-0 tokens, κ, `branch_argmax` (−1 at padding), `argmax_disagreement`, the confidence-policy selection at pass 1, the pass-1 re-predictions and κ, and the preservation of unselected tokens. I applied **my original** mutants to a fresh scratch copy of HEAD and ran the 7 model test files. Results: M3, M4, M5 and M6 are all **KILLED** by `test_generate_emits_fused_argmax_and_fused_kappa[2]`. The DV5 chunk mutants M1, M2 and M7 are still killed by `test_position_chunking_changes_memory_only`. The scratch file was restored and is identical to HEAD. | **Closed** |
| MJ2 | Full Experiment C table and "no evidence either way" | I compared every cell (12 evaluations × 3 policies: final accuracy, Δ, repaired, damaged) with my earlier extraction from `experiments/results/S4B_tiny128_seed0/metrics.jsonl` (`r_logtab.py`). All match after rounding. The summary statements also hold: confidence ≥ jsd at 4/5, jsd > random at 3/5, differences ≤ 1 pt, net change ≤ 1.6 pt. Nit: at step 700 the table calls the three policies a "tie", but random ends 1 token lower (0.9997). | **Closed** |
| m5 | Reference chosen by (edits, −matches, index) | Code: `error_labels.py:61-68`. A brute-force check on 2,000 random multi-reference cases gave 0 mismatches in best reference, edits and match count. The single-alignment brute-force check (3,000 cases, now also checking the returned match count) gave 0 mismatches. Part (a) recomputed is 0.459201, which equals both the logged 45.9% and the alternative I computed in the first review. New test `test_equal_distance_references_tie_break_to_more_matches` passes. | Closed |
| m4 | Score age and a `final_fresh` row | I recomputed part (b) at HEAD. Alignment rate: pass 0 0.6413, final 0.6402. Fraction stale: 0.764. Fresh-only AUROC: JSD 0.5202, κ 0.5910. All AUROCs equal `summary.json` to about 1e-16. | Closed |
| m1–m3, m9 (DV6), m10, m8 wording | Log wording | I read `research_log.md`. The reproducibility scope, the label-smoothing floor (1.150), the "evaluated during training" wording, the missing seed-null for CKA (and its rise to 0.959), DV6 and the DV5 rounding note are now all correct. | Closed |
| Suite | 114 passed | `REQUIRE_DATA=1 python -m pytest tests/ -p no:cacheprovider -q -W ignore::UserWarning -o addopts=""` gives **114 passed in 19.30 s**. | Verified |

**Still open (Stage-5 preconditions, unchanged):**
- **MJ3 (C1):** no validated error label and no ARCH/METH amendment. The best label still marks 45.9% of human-reference tokens as errors.
- **MJ4 (C4):** sustained throughput ×3 per model type, plus the re-costing.
- **m7:** chunk `branch_collapse_stats`.
- **m8:** §6.4 tie-break fraction, §4.5 seed-null CKA and mode-mixing diagnostics.

**New findings: no MAJORs.** Two nits:
- **(i)** The "tie" label at step 700 in the Experiment C table, as above.
- **(ii)** `experiments/results/C1_label_pilot/{config,summary}.json` record `dirty: True` at `2dae793`. That is probably the then-uncommitted review or log files. It does not matter, because I reproduced every number at HEAD with my own code.

**Separating the claims:**
- The tests pass, and they now pin the fused output and the signals.
- The model fits 32/128 pairs exactly (verified in the first review).
- Nothing yet speaks to the disagreement hypothesis.
