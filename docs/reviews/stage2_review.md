# Stage 2 Independent Review

Reviewer: Independent Reviewer agent. Date: 2026-12-30.
Documents reviewed: `stage1_decisions.md` (D1–D9), `mathematical_architecture.md` v0.2.1 (ARCH), `experimental_methodology.md` v1.1.1 (METH), `literature_review.md` §9 (LIT), `experiments/reports/cpu_benchmark.json`, and `stage0_review.md` as the baseline.
Scratch scripts, all in `C:\Users\Dell\AppData\Local\Temp\claude\s\871868518532\scratchpad\s2\`:
- `params_bench.py`: rebuilds the models with `torch.nn`, counts parameters, and measures relative training throughput on this machine;
- `e2e_check.py`: split counts, canonical-MR overlap and near-duplicate rates on the pinned E2E files;
- `refagree.py`: positional agreement between human references.

The E2E files were downloaded at the pinned commit into `scratchpad\e2e_full\`.

## Verdict

**APPROVE WITH CONDITIONS.**

- There are no BLOCKERs.
- There are six MAJORs. Each one becomes a condition with a deadline (§5). The most important is MJ1: the token-error label, as defined, is not valid for a multi-reference dataset. It feeds the central claim (H_dis), the error head and the stop head, so it must be redefined **before any Stage-5 run**.
- The architecture, parameter matching, FLOP accounting, AR fairness protocol, dataset choice and split procedure are sound, and I verified them independently.

---

## 1. Stage-0 findings: status

Counts: **19 fixed, 4 partially fixed, 0 not fixed** (2 blockers, 8 majors, 16 minors, 3 of which are LIT items).

| Finding | Status | Evidence |
|---|---|---|
| **B1** run matrix infeasible; warmup broken | **Fixed** | METH §6: fixed 6M-token budget, no wall-clock cap, 53.9 CPU-h + ~6 h contingency in priority order, warmup 10% (293 steps), decode every 10% of steps, token unit stated (src+tgt, as the benchmark). I checked the row arithmetic (§3). Residual realism risk: MJ5. |
| **B2** composite score gameable | **Fixed** | METH §8 and §10: no composite score or tournament, Pareto fronts, one rule per ablation, copy-rate shown next to `sim_src` (D8). |
| **M3** QQP split biased by key order | **Fixed** | QQP dropped. E2E official splits are used, and only dev is carved, by salted SHA-1 over the canonical MR in hash order (METH §2.1). Verified on the pinned files: 4,862 / 547 / 630 MRs, with raw MR count = canonical MR count in every split and 0 canonical overlap between any pair of splits. All references of an MR stay in one split. |
| **M4** parameter targets conflict | **Fixed** | D2 rule applied in ARCH §8.3 and METH §9. All counts reproduced exactly (§2). |
| **M5** AR comparison unfair | **Fixed** | METH §7: KV cache with an equivalence test; greedy main row and beam 4 in a separate row; raw data for all four; R19 teacher on the same partition; fixed 4 threads pinned to P-cores, plus a per-system-best row. |
| **M6** selection and scoring on the same set | **Fixed** | Disjoint val_select (200) and val_eval (347); every model selected by val_select BLEU. New, related problem: MJ2 (which decoder selects the B4 checkpoint). |
| **M7** FLOP story incomplete | **Fixed** | ARCH §9 and §11: C-memory K/V recomputed every pass, FLOPs stated per (I, ℓ, beam), AR uses T+1 steps. I re-derived CEPR I=4 = 1.341 and AR greedy = 0.446 GFLOPs exactly. |
| **M8** H-tests unbudgeted; novelty claims not tested | **Partially fixed** | Every arm now has a run id (METH §5.1). Disagreement re-masking is central, and the learned stop head is ablation G. But the AR+A2 arm that LIT claim 1 needs is reserve R21, outside the budget. Claim 1 stays untestable unless R21 runs, so it must not appear in the framing unless it does. |
| **M9** token budget vs wall-clock | **Fixed** | Token budget only (D6; METH §6.2). |
| **M10** strong baselines missing | **Partially fixed** | AR 6+1 is a 1-seed supplementary row (R15). GLAT/CTC is a reserve row (R20). Accepted by D9.6; the remaining limitation must be stated in the report. |
| m1 γ redundant | Fixed | ARCH §3.1: γ removed; 0.948 verified. |
| m2 Config 3 percentage | Fixed | ARCH §8.3: −27.25%, verified (4,922,953 / 6,767,177). |
| m3 T_max = 128 | Fixed | S_max = T_max = 64 (D9.3), justified by eval references up to 81 tokens. |
| m4 special tokens | Fixed | Six specials, all masked at canvas positions (ARCH §5.1; METH §3). METH's v1.0→v1.1 change-log row still says "5 tokens" (n4). |
| m5 pseudocode bugs | Fixed | ARCH §10.2 uses `where`/`scatter_`, per-row n_t and `.all(-1)`. Two new implementation issues: n1, n2. |
| m6 falsification criterion | **Partially fixed** | ARCH's change log adopts the METH criterion, but ARCH §12 still states "\|Δ\| > 2× seed std" (no X floor) and its own screening rule (δ_scr = the Mask-Predict seed std). See MJ3. |
| m7 A2(iii) gate closed at init | Fixed | tanh(α) gate with α=0 (ARCH §3.2). |
| m8 tokenizer leakage | Fixed | BPE trained on the post-split, post-filter train partition (METH §3). |
| m9 near-duplicate check | Fixed | All four field combinations; every hit removed (METH §2.3). Measured on the real files (exact Jaccard ≥ 0.9 on character 5-grams): MR–MR flags 36 train MRs (286 rows), ref–ref 34 rows, 314 rows in total (0.75% of train). The cost is negligible. |
| m10 KD details | Fixed | METH §5.4 (R19). |
| m11 divergence definition | Fixed | METH §12. |
| m12 Holm size; seed averaging | **Partially fixed** | m = 8 and a two-level bootstrap. But the §10.2 rules give the key claim two chances ("or") that the family does not count (MJ4). |
| m13 T vs I | Fixed | I is used throughout. |
| m14 Jot author list (LIT) | Fixed (not re-verified) | LIT [70] now gives the v4 author list and explains how it differs from v1. |
| m15 CAI-dLLM venue (LIT) | Fixed | LIT [71]: INLG 2026, Anthology id given. |
| m16 A6; token-level fusion | Fixed | LIT header reconciles A6. ARCH §4.3 fuses by mean of probabilities, and §4.5 adds repetition diagnostics. |
| Missed items (EOS conventions, length clamp, determinism, eval cost, ensemble control) | Fixed | ARCH §5.1–5.2; METH §6.3, §6.5, §5.3. Independent ensemble = B3 s1+s2, inference-only. |

---

## 2. Parameter counts: independent rebuild

Script: `scratchpad\s2\params_bench.py`. It uses `nn.TransformerEncoderLayer` / `nn.TransformerDecoderLayer` (norm_first, GELU), a tied embedding plus output bias, 64-row positional tables, a 64-class length head, A2(i) scalars (4 + 5), and one final LN per branch. The AR model uses a causal mask and one final LN.

| Model | Claimed | Recomputed | Δ |
|---|---|---|---|
| CEPR-Net reference (K=2×2, A2(i)) | 6,767,177 | 6,767,177 | 0 |
| A: no cross-encoder | 6,767,168 | 6,767,168 | 0 |
| C: K=1×4 + A2 | 6,766,665 | 6,766,665 | 0 |
| H: K=3×1, decoder d_ff 1367 | 6,767,438 | 6,767,438 | 0 |
| H: K=4×1 | 6,768,201 | 6,768,201 | 0 |
| Mask-Predict / Vanilla NAT | 6,766,656 | 6,766,656 | 0 |
| AR 3+4 | 6,750,208 | 6,750,208 | 0 |
| AR 6+1, encoder d_ff 1031 | 6,768,682 | 6,768,682 | 0 |

**No mismatch.** Every model is within ±3%; the largest gap is −0.25% (AR). Caveat for Stage 3: an AR model with a hand-written KV cache will not use `nn.TransformerDecoderLayer`, so `param_budget.py` must count the *implemented* modules, not a proxy built from library layers.

---

## 3. Internal consistency and budget

**Consistent between the two documents** (checked): S_max = T_max = 64; specials; reference id and counts; model ids (METH §4.1 and §9 = ARCH §8.3 and §16); the per-branch CE loss is referenced, not redefined; the D9.5 head-fitting splits; the §6.4 policy list.

**Training FLOPs per token pair.** Re-derived:

| Model | Benchmark | Reference | AR / NAT | Mask-Predict | K=3×1 | K=4×1 |
|---|---|---|---|---|---|---|
| M FLOP / pair | 57.5 | 41.2 | 41.2 | 38.0 | 44.2 | 47.5 |

All match METH §6.1.

**Run-row arithmetic.** Checked:

| Row | Recomputed |
|---|---|
| R05 | 6M / 930 = 1.79 h |
| R07 | 6M / 1009 = 1.65 h |
| R02 | 3.6M / 930 = 1.08 h |
| R16 | 6M/867 + 6M/807 = 1.92 + 2.07 = 3.99 h |
| R14 | 2 × (1.79 + 1.65) = 6.88 h |
| R13 | 11.47 h = 10.47 h training + 2 × 0.5 h head fits. This works out but is not labelled; label it. |

The stage totals (30.5 / 1.3 / 6.1 / 16.0) and the 53.9 h total add up.

**Is FLOP scaling plausible on this CPU?** I measured it. Same session, 16 threads, batch 32 × (32+32), fwd+bwd+AdamW, 2 interleaved repeats, synthetic tokens. In tok/s:

| Model | Repeat 1 | Repeat 2 | Mean |
|---|---|---|---|
| Benchmark model | 998 | 814 | 906 |
| CEPR reference (2 sequential branches, gather-then-head) | 1,195 | 1,114 | 1,155 |
| Mask-Predict | 1,254 | 1,229 | 1,241 |
| AR | 1,250 | 1,026 | 1,138 |
| K=4×1 | 1,036 | 1,000 | 1,018 |

- **Benchmark to reference:** the measured speed-up is ×1.27, against ×1.40 predicted by FLOPs. FLOP scaling is about **9% optimistic**, as you would expect: most of the FLOPs saved come from the big head GEMM and one encoder layer, which run efficiently, while fixed overhead stays.
- **Among the 6.8M models**, FLOP scaling holds well. Measured vs predicted ratios to the reference: Mask-Predict 1.07 vs 1.08; K=4×1 0.88 vs 0.87; AR 0.99 vs 1.00.
- **Run-to-run noise** on this laptop is up to 20% (benchmark 998 vs 814).

Implication: the realistic planning rate for the reference is about 850 tok/s, not 930. Over 47.4 training hours that costs about 4.5 h, which uses most of the ~6 h contingency (MJ5, MJ6). A Stage-4 re-measurement gate exists (METH §6.1: 50 steps, recompute if more than 10% below plan), and budgets are recomputed before each stage (§6.4). Both are good, but 50 steps cannot catch sustained thermal throttling on a 28 W laptop part (MJ5).

**Inconsistencies found:** MJ3 (decision rules), n3 (ARCH §8.3 labels), n4 (stale change-log row). D9.4 gives METH ownership of decision rules, yet ARCH §12 restates them differently.

---

## 4. New findings

### BLOCKER

None.

### MAJOR

**MJ1. The token-error label is single-reference and positional on a multi-reference task, so it is dominated by paraphrase choice (ARCH §5.3, §6.6, §6.5 S4 target; METH §5.3 "designated reference r\*").**

- Evidence (`refagree.py`, E2E dev, word level): two *human* references of the same MR disagree at **91%** of positions on average (4,125 pairs), and at **72%** even when both have the same length (380 pairs).
- So a model that produces a perfectly valid alternative realisation is labelled roughly 70–90% "wrong" against r\*. The oracle length |r\*| does not pin down the mode.
- This makes z_i mostly a measure of *aleatoric* paraphrase choice, which is exactly what κ and entropy capture and what d is designed to ignore (ARCH §6.8, ambiguity-churn check). H_dis (confirmatory test #6) is therefore biased against disagreement.
- The error head (policy e), the stop-head target E_b^(t) and the collapse criterion's AUROC(d) < 0.55 and d^arg-on-errors terms all inherit the same noise.

*Fix (before Stage 5, as a pre-registration amendment):*
- Primary label: a multi-reference, alignment-based word-level QE label, in the WMT QE convention [121]. For each pass's draft (masked positions filled with the current argmax), choose the reference with minimum TER among *all* of the MR's references. Then mark BAD every draft token that is not matched in the TER alignment, computed on BPE tokens and mapped to canvas positions.
- Keep the r\*-positional label as a secondary label and report the base rate under each.
- Use the same primary label for the error-head target and the stop-head target.
- Add a label-free collapse criterion: pass-0 median d / log K, and overall d^arg, each against the seed-null.
- On a pilot checkpoint, check that a held-out human reference scored as a "draft" gets a BAD rate under 15% with the new label.

**MJ2. The B4 checkpoint and lr are selected under policy (c) at I=4, which tilts the within-checkpoint comparisons that use the same checkpoint (METH §7.5, §4.1; tests #7 and #8).**

- The E-policy test, (c) vs (b) on the same checkpoint, and the D/E test, I* vs I=1, are run on a checkpoint chosen from 33 candidates (11 checkpoints × 3 lr) to maximise BLEU under (c) at I=4.
- Wherever the (c)−(b) or I=4−I=1 gap varies across candidates, this selects for it. The tilt is small but systematic, and it falls on the key claim.

*Fix:* select every CEPR variant with a policy-neutral criterion: val_select BLEU at I=1, which needs no re-masking policy, or val_select loss. Alternatively, keep (c) but repeat tests #7 and #8 on the checkpoint chosen under (b), and require the conclusion to hold for both. Pre-register this before Stage 5.

**MJ3. The two documents pre-register conflicting decision rules, and the policy used for A/B and C is ambiguous (ARCH §12 vs METH §10.2).**

| Item | ARCH §12 | METH §10.2 |
|---|---|---|
| F | ≥ 30% fewer passes | ≥ 20% fewer passes |
| G | fewer passes than the best threshold rule "by bootstrap CI" | ≥ 15% fewer passes than the better of fixed I* and (f) |
| E-policy | (c)/(d) must beat (b) **and** the best cheap control, at **I=4**; (e) must also have a higher AUROC | vs (b) only, at **I\***; (e) judged by rule (2) alone |
| Final threshold | 2× seed std | max(2σ, X = 1.0 BLEU) |
| Screening | δ_scr = Mask-Predict seed std | 2σ_seed pooled |
| A/B and C | decided with policy (b) | "main-row decoders"; for K ≥ 2 the selection decoder is (c). METH also reports C under both (b) and (c) without saying which one decides |

Conflicting rules on the same claim give the analyst a choice after seeing results.

*Fix:* delete the "Retain if / reject if" column from ARCH §12 and reference METH §10.2. In METH §10.2, state for each rule the exact decoder (policy, I, ℓ). I recommend (b) at I=4 for A/B and C, with (c) as secondary. Adopt the stricter E-policy condition from ARCH: (c)/(d) must also beat the best cheap control.

**MJ4. The rules give the key claim two chances each, but the Holm family counts one (METH §10.2 vs §11.3).**
- H_dis is retained if AUROC(d) − AUROC(κ) **or** ΔAUROC(κ+d vs κ) passes.
- The E-policy rule passes if (c) **or** (d) beats (b).
- The family contains only "AUROC(d) vs AUROC(κ)" and "(c) vs (b)".

*Fix:* either designate one primary contrast for each (recommended: ΔAUROC(κ+d vs κ), since it matches the "adds to it" wording of D4, and policy (d)), or put both alternatives in the family, giving m = 10.

**MJ5. Budget realism: measured scaling is about 9% below the FLOP plan, and the Stage-4 gate is too short to catch sustained throttling (METH §6.1).**

- See §3. The plan's 930 tok/s for the reference is likely about 850.
- The 50-step gate runs on a laptop that showed 20% run-to-run variation. Hours-long runs on the i7-1360P are prone to thermal and power throttling, which a 50-step burst does not reveal.

*Fix (Stage 4):*
- Measure each model type with the real data pipeline: bucketing, masking, the restricted-vocabulary loss and checkpoint decodes. Use at least 10 minutes sustained, with 3 repeats, on AC power with the fixed power plan, and use the median.
- Re-cost §6.4 from that measurement and publish the revised cut line before R02.
- Recompute from the measured hours of R05–R08 (this is already planned).

**MJ6. The fallback for collapse, H_div, has no real budget, and the confirmatory family depends on the lowest-priority row (METH §5.1, §6.4, §11.3; ARCH §12).**

- (a) If collapse fires, Component 4 can only be rescued by H_div. ARCH says H_div is "promoted to priority 2"; METH funds it "from the contingency". By MJ5, the contingency will be largely spent on the throughput shortfall.
- (b) Confirmatory comparison #2 (B4 vs B2, Vanilla NAT) needs B2 at 3 seeds. That is R18, the last row and the first to be cut.

*Fix:*
- Pre-register that if the collapse criterion fires on B4 s1 (R08), H_div source 2 (1 seed), and source 3 if needed, displace R17 (Stage 7, 6.1 h). Collapse is detectable early and cheaply: JSD and d^arg are logged during the R04 lr grid (about 4 h in) and in R08 (about 12 h in), which is good.
- Either move R18 above R15–R17, or state that if R18 is cut, #2 leaves the family (m = 7) and is reported as exploratory.

### MINOR

- **n1. Label smoothing with −inf breaks training (ARCH §10.1).** The pseudocode sets `logits[:, SPECIALS] = -inf` and then calls `CE_ls`. I verified that `F.cross_entropy(..., label_smoothing=0.1)` returns **inf** with −inf logits (with −1e9 the loss is about 3e7). *Fix:* compute the logits only over 𝒱° columns (ids 6..V−1, so `H @ E[6:].T + b[6:]`) with targets shifted by 6. This also matches §7.1, which smooths over 𝒱° only.
- **n2. No canvas padding mask, and JSD includes padding (ARCH §10.2).** The branches are called without a key-padding mask, so positions ≥ T̂ (filled with [MASK]) are attended to. The stop features, H_dis metrics and the training-time JSD monitor must use valid positions only. *Fix:* pass `tgt_key_padding_mask = ~valid` to every block; mask every reduction over positions with `valid`.
- **n3. Stale labels in ARCH §8.3.** The table still uses "B: single decoder K=1×4" and "G: K=4×1 / K=3×1", while §12 and METH use C and H. *Fix:* relabel.
- **n4. Stale METH change-log row.** The v1.0→v1.1 m4 row says "One list of 5 tokens". Add "(superseded in v1.1.1: six)".
- **n5. JSD numerics and the tie-break.** In fp32, H(p̄) − mean H(p_k) cancels: on near-identical branches I got exactly 0.0, and in other cases noise near 1e-6. So `d + 1e-6·κ` does *not* degenerate to (b) under near-collapse, as ARCH claims (§6.4, C9); it degenerates to ranking by noise. *Fix:* compute d as the mean of KL(p_k ‖ p̄) from log-softmax in float64, and quantise d to 1e-4 before adding the κ tie-break. That makes the reported tie-break fraction well defined.
- **n6. Trajectory policy for the error head is ambiguous (ARCH §6.6).** It says "(b) or (c)". *Fix:* use (b), consistent with H_dis, and report AUROC(e) on (c) trajectories as a shift check.
- **n7. Short-horizon lr grid (METH §6.2).** Each lr is tried at 1.2M tokens with the full schedule shape. Short horizons favour higher lr, so the choice may not transfer to 6M. The same bias applies to every family, so this is acceptable. Report the full-budget val_select curve for the chosen lr.
- **n8. Possible under-training, not verified.** The plan gives about 3 epochs and 2,930 steps. CMLM-type models usually converge more slowly than AR, which could favour AR and flatten the refinement effects. *Fix:* pre-register a plateau diagnostic: flag a run "not converged" if val_select BLEU gains more than 1.0 over the last 20% of tokens, and report the flag next to every comparison.
- **n9. Preservation bias (LIT L7, [145], [151], [152]).** SMART-style training is off, so re-predictions may mostly reproduce the same token. The plan measures change, repair and damage rates, which is correct. State in advance that a change rate below about 10% at pass 1 makes the E-policy comparison uninformative, not negative.
- **n10. R13 hours are unlabelled.** The 11.47 h includes 1.0 h of head fitting under "Train h". Label it.

### Checked and found sound (brief)

- **Mask-Predict vs CEPR fairness.** Equal A per pass (4), equal I, identical masking and loss shape. The +15% head FLOPs are reported. Policies (a)–(e) run on the same checkpoint with the same count schedule. This satisfies LIT L2 / [146] matched-NFE.
- **Test leakage: none found.** Heads are fit on train-split trajectories; τ, τ_q, w, I*, lr, checkpoint, isotonic maps and the logistic combination are fit on val_select; comparisons are on val_eval; test is used once with a commit hash. Removing train rows near-duplicate to test is decontamination, not leakage.
- **Dataset licence.** CC BY-SA 4.0 confirmed at the primary source: the README at the pinned commit (`raw.githubusercontent.com/.../ab0d967.../README.md`, section "License") and the GitHub repo page both read *"Distributed under the Creative Commons 4.0 Attribution-ShareAlike license (CC4.0-BY-SA)"*. Split row and MR counts match METH §1.1 exactly. One oddity: one dev MR has 43 references, which can dominate per-MR multi-reference BLEU slightly. This is harmless.
- **AR fairness.** KV cache with a token-identical and 1e-5 logit test; greedy main row; T+1 steps; fixed 4 threads plus per-system-best; latency in a fresh subprocess with warm-up, 5+ repeats, median and IQR.
- **Implementation.** Length is fixed before branches run. T̂ is clamped. [MASK] and other specials cannot be emitted at canvas positions. The cost of the K heads is counted, at 25% of FLOPs.

---

## 5. Conditions of approval

| # | Condition | Deadline |
|---|---|---|
| C1 | MJ1: multi-reference, alignment-based token-error label adopted for H_dis, the error head and the stop head; label-free collapse criterion added; pilot BAD rate on a held-out human reference reported | METH/ARCH amendment before R02; pilot check in Stage 4 |
| C2 | MJ2: policy-neutral checkpoint and lr selection for CEPR variants, or the dual-selection robustness requirement for tests #7 and #8 | Before Stage 5 |
| C3 | MJ3 + MJ4: one set of decision rules (METH §10.2), with the decoder stated for each rule; ARCH §12 references METH; one primary contrast per claim, or the Holm family enlarged | Before Stage 5 |
| C4 | MJ5: sustained real-pipeline throughput measurement (≥ 10 min × 3) per model type; §6.4 re-costed and the cut line published | End of Stage 4 |
| C5 | MJ6: H_div displaces R17 if collapse fires; R18 moved up, or comparison #2 made conditional | Before Stage 5 |
| C6 | n1, n2, n5 fixed in code, with unit tests: finite loss with label smoothing; padding-invariant outputs; JSD ≥ 0 and exactly 0 for identical branches | Stage 3 (synthetic gate R01) |

The amendments for C1–C3 and C5 are made in the documents before they are frozen, so no deviation-log entry is needed. The reviewer re-checks only the amended sections; no full re-review is required.
