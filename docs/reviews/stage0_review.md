# Stage 0 Independent Review

Reviewer: Independent Reviewer agent. Date: 2026-12-30.
Documents: `mathematical_architecture.md` (ARCH, draft v0.1), `experimental_methodology.md` (METH, "pre-registered v1.0"), `literature_review.md` (LIT).
Scratch script for the parameter and FLOP recomputation: `C:\Users\Dell\AppData\Local\Temp\claude\s\871868518532\scratchpad\params.py`. It builds the modules with `torch.nn` (pre-LN `TransformerEncoderLayer` / `TransformerDecoderLayer`, `LayerNorm`, `MultiheadAttention`, `Linear`) and counts `numel`.

## Verdicts

| Document | Verdict |
|---|---|
| ARCH | **Accept with required changes.** The math, the parameter counts and the FLOP table check out. The required changes are about consistency with METH, the Config 2/4 FLOP accounting, and an ablation list that has no budget. |
| METH | **Reject v1.0 (revise to v1.1 before any run).** At the measured throughput the run matrix cannot be executed. The tournament score can be won by a fast, low-quality model. The QQP split procedure is ambiguous in a way that can bias test. The AR comparison is not fair as written. All of these are cheap to fix, but they must be fixed *before* the pre-registration is frozen, not afterwards through the deviation log. |
| LIT | **Accept with required changes.** 10 of the 10 spot-checked papers exist. There is one author-list error and one missing venue. The novelty analysis is appropriately sceptical, but the contributions it names are not the ones ARCH actually tests. |

## What I verified and found correct (brief)

- **ARCH §8.2/8.3 parameter counts: all correct.** Recomputed with torch.nn:

  | Item | Claimed | Recomputed |
  |---|---|---|
  | Encoder block / decoder block / LN / MHA | 789,760 / 1,053,440 / 512 / 263,168 | same |
  | Baseline, L_enc=3 / 4 | 8,738,506 / 9,528,271 | same |
  | Config 1 | 8,740,044 / 9,529,809 | same |
  | Config 2 | 8,747,722 / 9,537,487 | same |
  | Config 3 unshared | 8,739,018 / 9,528,783 | same |
  | Config 3 shared (compute-matched) | 6,632,138 / 7,421,903 | same (but see m2) |
  | Config 4 | 8,749,260 / 9,539,025 | same |
  | AR reference | 8,705,610 / 9,495,375 | same |
  | A2(i), n=3/4 | 10 / 15 | same |
  | A2(ii), n=4 | 263,698 | same |
  | Widened-FFN control d_ff'=1152 | ≈263,698 | 262,656 (−0.4%, fine) |

- **ARCH §8.4 FLOPs: correct.** At S=T=32 the recomputed values are: encoder 0.2055, cross K/V 0.0336, one NAR pass 0.3743, NAR total for I=1/2/4/10 0.613/0.988/1.736/3.982, and AR total 0.611 GFLOPs. The claim that "one NAR pass ≈ full KV-cached AR decoding" holds: the NAR decoder side, including cross K/V, is 0.408 vs 0.406 for AR. The head-row saving factor (I+1)/(2I) is also correct. The caveats are in M7.
- **Refinement schedule (ARCH §6, C5): no off-by-one.** With n_0=T̂ and n_t=⌊T̂(I−t)/I⌋ for t=1..I−1 there are exactly I passes, which matches Mask-Predict. I=1 is pure NAR.
- **Gold leakage and hidden AR dependencies:** none found. The gold T is used only to build the training canvas and as the length-head target. Inference (§9.2) uses only T̂, the model's own confidences and the encoder memory. Length is fixed before any branch runs. Neither the stop-head target nor the SMART gold labels are used at inference. The AR teacher is data-side only and is flagged as such.
- The CKA, load-balancing KL and gate-entropy formulas are correct. The memory estimate (logits 65 MB for 2k tokens; weights plus Adam ≈ 140 MB) is correct.
- **METH §7:** the claim that the 3-seed std has a 95% CI of roughly 0.5× to 6× is correct (χ²₂ gives 0.52× to 6.28×). The QQP, CommonGen and ASSET split sizes match the public numbers I know. The SARI unit-test value 26.95 matches the `evaluate` documentation example.

---

## Findings

### BLOCKER

**1. BLOCKER: the run matrix is infeasible at the measured throughput, and the optimiser schedule breaks (METH §3.1–3.5, §6, §11; ARCH §12).**
- METH assumes 1.5k/2k/3k tokens/s. The dev machine measured about 900 tokens/s on an 11.5M 4+4 model, which is 1.7–3.3× slower.
- Under the 100-minute cap, a run can see at most 900 × 6,000 ≈ **5.4M tokens**. So:
  - every QQP tournament run (8.5M) and every QQP final run (11M) hits the cap;
  - a "final full-data" run sees about 1.2 epochs of 135k pairs, *fewer* tokens than the tournament runs. The final stage therefore adds cost but no extra training.
- At 4,096 tokens per batch, 5.4M tokens is about **1,318 optimiser steps** (8.5M would be 2,075). Because warmup is 1,000 steps, peak learning rate arrives at about 76% of training. Checkpoints come every 1,000 steps and val_small BLEU every 2,000, so NAR checkpoint selection has at most one decode to choose from.
- Run count, as I read the documents:
  - QQP tournament: screening (≥12 runs) plus top-4 and 8 baselines × 3 seeds (≈36);
  - QQP final: 45;
  - two secondary tasks: ≈48 plus raw-condition extras;
  - three AR teachers (15M parameters, so slower than 900 tok/s);
  - ARCH §12 H1–H12: ≈16 new training arms × 3 seeds ≈ 48.

  That is roughly **190 runs × ~100 min ≈ 310+ CPU-hours, about 13 days of nonstop compute**, before evaluation and latency benchmarks. METH's own figure of about 108 h already excludes the tournament and the ARCH ablations.
- **Fix (cut list, in priority order):**
  - (a) Drop the QQP "final on full train" stage. Use the train_50k tournament runs at 3 seeds as the reported QQP results.
  - (b) Run the raw condition only for slots 2, 3, 8 and AR.
  - (c) Keep one secondary task (CommonGen is cheapest at about 22 tokens per pair) with slots 1, 2, 3 and 8 only, and drop WikiAuto to "if time remains".
  - (d) Merge the ARCH H-tests into the tournament candidates. Keep only H1a, H2, H6 and H11 as training arms; H5, H9 (rules), H10 and H12 are evaluation-only. Defer H1b, H4, H7 and H8.
  - (e) Re-run at 3 seeds only the top 2 plus slots 1–3.
  - (f) Set warmup to about 10% of the expected steps (about 150), or halve the batch to 2,048 tokens. Decode val_small every 250–500 steps.

  This brings the plan to about 45 runs, or 75–90 h. Re-derive every budget from the Phase 0 measurement, and state whether "900 tok/s" counts source plus target tokens, since METH counts both.

**2. BLOCKER: the tournament score can be won by a fast, low-quality decoder (METH §6.1–6.2).**
- Quality-type criteria (C1–C3) carry 0.50 of the weight. Speed and size criteria (C5 0.10, C6 0.05, C7 0.10, C8 0.05, C9 0.05) carry 0.35, and C6 double-counts what C5 and C7 already measure.
- The normalisation is rank-based, so the worst-BLEU model loses only 0.25 on C1 however large the BLEU gap is. A one-pass vanilla NAT that ranks first on C5–C9 and on C10/C4 collects up to about 0.50 while ranking last on quality. That is enough to beat Mask-Predict or AR.
- The only quality-related gate is `copy_rate ≤ 0.5`.
- Further problems:
  - Ranks depend on which candidates are entered. Entering several near-identical variants of "ours" shifts everyone else's ranks.
  - C9 rewards sitting at the −5% edge of the parameter band.
  - C2 gives half its weight to `sim_src`, which rewards copying the input in a paraphrase task (copy-input scores 1.0), contradicting the iBLEU rationale.
  - Slot 8 is both a "baseline" and the tournament's output, which is circular.
- **Fix:**
  - Add a quality gate, for example C1 within X BLEU of the best NAR baseline, or non-inferiority to Mask-Predict by paired bootstrap.
  - Drop C6, or fold it into C7.
  - Replace `sim_src` in C2 with `sim_ref` only, and use iBLEU or a copy penalty.
  - Drop C9, since parameters are matched by construction, or make it a gate.
  - Use min-max (log for costs) as the primary normalisation and ranks as the sensitivity analysis, not the reverse.
  - Cap the number of "ours" variants per family that enter ranking.
  - Exclude slot 8 from the candidate set.
  - Simulate the score on fabricated plausible results before freezing, to confirm the AR, Mask-Predict and NAT ordering is not decided by C5–C9 alone.

### MAJOR

**3. MAJOR: the QQP component split is specified two contradictory ways, and one of them biases test (METH §1.5 QQP step 3).**
- The step says to assign components "by hash value: test if h < p_test" and also to "iterate in **component-key order** and stop when the target is reached".
- The component key is the lexicographically smallest member string. Filling test in key order would make it the questions that start with digits, quotes or "A…", which is a systematic topical and lexical bias.
- Separately, QQP positive pairs chain transitively into large components. A single giant component can swamp a 5k test target.
- **Fix:**
  - Sort components by their sha256 hash value, and fill test and then val greedily in *hash* order.
  - Report the size distribution of components and cap or exclude any component larger than about 1% of the target split.
  - Report the realised pair counts.

**4. MAJOR: the parameter targets in METH and ARCH conflict, and the matching strategies are opposite (METH §10; ARCH §4.1, §8.3, §11).**
- METH requires 9.5M ± 5% (9.025M–9.975M) and refuses to start runs outside that band. ARCH's recommended minimal Stage-3 model (L_enc=3) is **8,740,044, which is −8.0%**, so the pipeline would refuse to run it.
- METH pays for extra components by *shrinking* the variant's FFN or depth. ARCH instead *widens* the control's encoder FFN (§3, §8.3).
- **Fix:**
  - Either adopt L_enc=4 (9.53M, inside the band) as the reference, or re-centre the METH band on 8.74M.
  - Pick one matching rule. I recommend ARCH's rule (identical decoder blocks, O(Kd) glue) for decoder variants and widened-control matching for A2(ii)/(iii).
  - Record the choice in both documents.

**5. MAJOR: the AR comparison is not fair as written (METH §5.11, §6, §10, §4).**
- (a) METH never requires a **KV cache** for the AR decoder, while ARCH §8.4 and LIT [25, 26] assume one.
- (b) The "main" AR decoding uses beam 4, so C5 and C7 charge AR about 4× the decoder rows. My recomputation gives about 1.73 GFLOPs for AR at beam 4 against 0.61 for greedy. Meanwhile Mask-Predict at I=10 with ℓ=3 costs about **11.5 GFLOPs**, and vanilla NAT costs 0.61.
- (c) The tournament runs in the KD condition, but AR is trained on raw data only, so AR is scored on different data than every NAR model.
- (d) The KD teacher (up to 15M parameters, 6+6 layers) is larger than every student, and its training subset is unspecified. If it is trained on the full 135k pairs, the KD train_50k students indirectly see 85k extra pairs that the raw AR baseline never sees.
- (e) A single thread count T* chosen from *training* throughput may be suboptimal for batch-1 AR, which is dominated by matrix–vector products.
- **Fix:**
  - Mandate an incremental KV cache, for both self-attention and cached cross K/V, in the AR implementation, with a unit test that cached and uncached outputs are identical.
  - Enter AR greedy in C5 and C7, and report beam 4 as quality-only.
  - Train AR in the KD condition for the tournament.
  - Train the teacher on the same subset as the students.
  - Measure latency at both T* and the per-system best thread count, and pin process affinity to P-cores, because the hybrid P/E cores make scheduling noisy.

**6. MAJOR: checkpoint selection and the tournament use the same set, under different criteria per model family (METH §3.5, §6).**
- NAR checkpoints are selected on **val_small BLEU**, and the tournament then scores BLEU on the same val_small. AR checkpoints are selected on val loss.
- This gives NAR models an optimistic selection bias that AR does not get.
- **Fix:** select every model's checkpoint by the same criterion (val loss, or BLEU on the rest of val excluding val_small), and keep val_small for tournament scoring only.

**7. MAJOR: ARCH's FLOP and latency story omits several factors that change the conclusion (ARCH §8.4, §9.2).**
- (a) In Configs 2 and 4 the fine branch cross-attends to [M; C], and C depends on the canvas. Its cross K/V must be **recomputed every pass**, so "cross K/V cached for all I iterations and all branches" (the diagram, §8.4 and `cache_cross_KV`) is false for these configs, and their per-pass FLOPs are understated.
- (b) The worked table compares NAR at ℓ=1 against greedy AR. Length beam ℓ multiplies NAR FLOPs by ℓ, and AR beam b multiplies AR decoder FLOPs by about b. Both must appear in the H10 and H12 tables.
- (c) AR needs T+1 steps because of `[EOS]`. This is minor.
- **Fix:** add a per-config FLOP row that includes the C-memory K/V, and state FLOPs as a function of (I, ℓ, beam).

**8. MAJOR: the H-tests in ARCH have no budget, and the novelty claims in LIT are not what ARCH tests (ARCH §12; LIT §7; METH §10).**
- ARCH lists 12 hypotheses, each "3 seeds". Most need new training arms, and none appear in the METH run matrix (see finding 1).
- METH slots 4–7 ("ours without/with cross-encoder attention", "parallel branches", "refinement") have **empty definitions** and no mapping to ARCH Configs 1–4 or A2(i)–(iii). As specified, slot 7 is indistinguishable from slot 3 (Mask-Predict).
- LIT §7 names the defensible contributions as:
  1. A2 helps **NAR more than AR**. ARCH has no AR+A2 arm, so this cannot be tested.
  2. **Inter-decoder disagreement** as the re-masking signal. ARCH re-masks on fused confidence only.
  3. A **trained halting head**. ARCH's stop head is optional, off in the minimal config, and a simple BCE head rather than PonderNet-style.
- So the planned experiments would test the components LIT judges not novel, and skip the ones it judges possibly novel.
- **Fix:**
  - Fill in slots 4–7 with exact config IDs.
  - Add an AR + A2(i) arm, which costs one run per seed, to support claim 1.
  - Either add a disagreement-based re-masking variant (for Config 1 it is free at inference: use 1 − agree_ij or the JS divergence across branches as the re-mask score), or drop claim 2 from the project framing.
  - Keep the stop head in at least one tournament candidate.

**9. MAJOR: the token budget and the wall-clock cap interact inconsistently (METH §3.3).**
- Variants with extra training passes (SMART, per-branch heads, GLAT) are supposed to receive "the same token budget". At about 900 tok/s, every run hits the 100-minute cap first.
- Heavier variants therefore see *fewer* tokens, and the comparison silently becomes wall-clock-matched for some runs and token-matched for none.
- **Fix:** pre-register one matching axis. Either use a fixed token budget sized so that the heaviest variant finishes inside the cap, or declare a wall-clock budget explicitly and report tokens seen.

**10. MAJOR: the baseline set omits the strong baselines that LIT says are mandatory (METH §10; LIT [24, 25], Recommendations 1–2).**
- There is no deep-encoder / shallow-decoder AR baseline (Kasai et al. [25]: "This baseline must be included").
- There is no strong single-pass NAT (GLAT or CTC). Vanilla NAT is a weak baseline, so "beats NAT" is not informative.
- **Fix:**
  - Add AR with a 6-layer encoder and a 1-layer decoder at the same parameter count as an AR variant. It costs one slot, and its latency is the most important comparison on CPU.
  - Make slot 2 GLAT, or at least report it.

### MINOR

**m1.** ARCH §2: γ is redundant with the LN_enc gain (an exact reparameterisation). The "≈93% on H_n" figure holds for n=4; for n=3 it is 95%. *Fix:* drop γ or note the redundancy.

**m2.** ARCH §8.3: the Config 3 shared row says "−24%", but at L_enc=4 it is −22.1%. *Fix:* give the percentage per column.

**m3.** ARCH §1/§8.3: S_max=T_max=128, while METH filters to ≤40 (QQP), ≤64/48 (WikiAuto) and ≤32 (CommonGen). That leaves unused positional rows and length classes (about 33k idle parameters, which ARCH counts toward the match). *Fix:* set T_max per task (for example 48) and recount (−256 parameters per position removed, −257 per length class).

**m4.** ARCH §5 vs METH §2: the special-token sets differ (ARCH has 5, with no `<sep>`; METH has 6). The vocabulary restriction masks PAD, MASK and BOS but not UNK, EOS or SEP. A predicted EOS mid-canvas truncates the output under §7's strip rule, which is an implicit length change. *Fix:* use one token list, and also mask EOS, SEP and UNK at valid canvas positions for the NAR models.

**m5.** ARCH §9.2 pseudocode:
- `c[active][masked] = max(p[masked])` is chained advanced indexing, which is a **silent no-op** in PyTorch because it writes to a copy.
- `done = (Ynew == Y[active])` needs `.all(-1)`.
- n_t must be computed per row from each row's T̂_b.

*Fix:* write it as `c[idx_active.unsqueeze(1), masked_idx] = ...` or an equivalent scatter.

**m6.** ARCH §12 H1a falsifies "if Δ ≤ seed std". METH §7 calls a difference robust only if the bootstrap CI excludes 0 *and* Δ > 2 × the seed std. *Fix:* use the METH criterion in ARCH.

**m7.** ARCH §3 A2(iii): with w_g=0 and b_g=−5, the gate is 0.0067 and gradients into MHA^g are scaled by the same factor. With about 1.3k training steps (finding 1) it will almost certainly stay closed (F8), so the result would be a negative produced by the init. *Fix:* use b_g=−2, or a ReZero scalar with an MHA^g that is not gated at init.

**m8.** METH §2 tokenizer leakage risk: "trained only on the training split" is ambiguous for QQP, where official train and val are pooled and then re-split, and for CommonGen, where dev is carved out of train. *Fix:* state that the BPE is trained on the *post-split* train partition only (QQP: our train; CommonGen: train minus the dev concept sets), after the leakage filtering.

**m9.** METH §1.5 near-duplicate check:
- It covers only train source vs test source, and tolerates up to 0.5% of test.
- In QQP the direction is q1→q2, so a test source can near-duplicate a train *target*.

*Fix:* check all four field combinations, and remove every near-duplicate from train (there is no tolerance threshold, since removal is cheap).

**m10.** METH §4: the KD teacher is selected on val loss over the same val that NAR selection uses (acceptable, but state it). Distilled targets longer than the tgt ≤ 40 filter are unhandled. On QQP the teacher may copy its input heavily. *Fix:* re-apply the length filter after distillation, and report the teacher's copy_rate and iBLEU before adopting KD.

**m11.** METH §6.1 C10: "diverged = final val loss > 10% above best val loss" will flag healthy NAR runs, whose val loss often rises while BLEU still improves under label smoothing. *Fix:* define divergence as NaN/inf or a train-loss blow-up only.

**m12.** METH §7:
- The Holm family is about 20 comparisons; state its exact size.
- Averaging over seeds inside a sentence-only bootstrap understates variance.

*Fix:* add a two-level bootstrap that resamples seeds and sentences, or report the seed-level paired difference alongside.

**m13.** METH §5.11: "Mask-Predict uses T = 10" clashes with T meaning target length in ARCH. *Fix:* use I.

**m14.** LIT [70] Jot: the author list is wrong. LIT gives "Kohut, Shykula, Vysotskyi, Dmytryshyn, et al.". arXiv 2602.11133 lists Kohut, Shykula, **Khamula**, Vysotskyi, Rumezhak, Karpiv; there is no Dmytryshyn. The paper also appears on the NeurIPS 2026 virtual site, so recheck the "workshop" label.

**m15.** LIT [71] CAI-DLLM is listed as "arXiv 2026", but it is published at **INLG 2026** (ACL Anthology `2026.inlg-long.5`). LIT [24] Gu & Kong can be marked verified: Findings of ACL-IJCNLP 2021, pp. 120–133. LIT [99] changed its title between v1 and the current version; cite the version.

**m16.** LIT header note: LIT says A6 is undefined, while ARCH defines A6 as the tied output head. *Fix:* reconcile, so that LIT's component table covers A6. Note also that LIT §8 failure mode 1 (token-level fusion mixes modes) applies directly to ARCH Config 1's default per-token hidden-state fusion. ARCH should cite it and report a sequence-level coherence diagnostic, such as the repetition rate per branch versus fused.

### Literature spot-check (10 papers)

| Entry | Checked | Result |
|---|---|---|
| [5] SMART | exists; Ghazvininejad, Levy, Zettlemoyer; arXiv 2020 | Correct ("venue unverified" is right: arXiv only) |
| [24] Fully NAT | Gu, Kong; Findings ACL-IJCNLP 2021 | Correct; venue now verifiable |
| [27] RewriteNAT | Geng, Feng, Qin; EMNLP 2021 | Correct |
| [28] CMLMC | Huang, Pérez, Volkovs; ICLR 2022 | Correct |
| [33] Hybrid-Regressive NMT | Wang, Hu, Chen; arXiv 2022 | Correct |
| [36] NACF | Yang, Zou, Liu, Zhang; AAAI 2021 | Correct |
| [38] NADIR | Tomar, Abrol, Agarwal; AAAI 2026 | Correct |
| [46] RDM | Zheng, Yuan, Yu, Kong; COLM 2024 | Correct |
| [53] iLLaDA | Nie et al.; arXiv June 2026 | Correct |
| [70] Jot | Kohut et al.; arXiv 2602.11133 | **Author list wrong** (m14) |
| [71] CAI-DLLM | Amin, Afroz, Nikolopoulos | **Venue missing: INLG 2026** (m15) |
| [99] PDT | Robbins; arXiv 2512.10054 | Correct; the title changed across versions |

The novelty claims are calibrated about right ("combination and analysis contributions"). The overstatement problem is downstream: see finding 8.

### Missed items that will cause trouble in Stages 3–6

- **Target conventions.** AR needs `[EOS]` and NAR targets are stored without it. The data pipeline, the metrics and the length-head targets must handle both, and this is not specified (relates to m4).
- **Length beam vs T_max.** The top-ℓ lengths can exceed the filter maximum, and length-beam rows padded to max T̂ waste compute at batch 32. Clamp T̂ to the per-task maximum.
- **Determinism on Windows/MKL.** Results differ across thread counts. Freeze T* before *any* run, including the synthetic checks, and use `num_workers=0` (Windows uses spawn).
- **Evaluation cost is unbudgeted.** BERTScore, distilgpt2 and MiniLM on CPU for every candidate, plus Mask-Predict at 30 passes, plus latency at 3 repeats. Add it to the budget in finding 1.
- **No non-communicating ensemble baseline** for any multi-branch claim (LIT Recommendation 2). For Config 1, the uniform-gate arm in H4 partially covers this; make it explicit.
