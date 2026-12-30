# Experimental Methodology

Status: **v1.1, pre-registration draft** (2026-12-30). It replaces v1.0, which the Stage-0 review rejected. It must be re-checked by the reviewer (Stage 2) before any Stage-5 run. Nothing has been trained yet.
Owner: Experimental Scientist.
Scope: CPU-only training and evaluation of the single active architecture, **CEPR-Net** (serial encoder + cross-encoder communication + parallel decoder branches + disagreement-guided iterative refinement), against the four baselines of D3. Every model has about 7.7M parameters (estimate; §9).
Binding inputs: `docs/stage1_decisions.md` (D1–D8), `docs/reviews/stage0_review.md`, `experiments/reports/cpu_benchmark.json`. Parameter formulas come from `docs/mathematical_architecture.md` §8 (being revised in parallel to v0.2; see §15 for the points that need agreement).

Once the reviewer accepts this document, every later change goes into the **Deviation log** (§16) with a date and a reason. Sections are not edited silently.

---

## Change log v1.0 → v1.1

| Finding | What v1.0 did | Fix in v1.1 | Where |
|---|---|---|---|
| **B1** run matrix infeasible; warmup broken | Planned at 1.5–3k tok/s, ~190 runs, 100-min cap, 1,000 warmup steps | Planned at the measured **800 tok/s** (11.48M), scaled by compute-relevant parameters. 20 rows in priority order, **59.8 CPU-h** for Stages 5–8 including data prep and evaluation, cut from the bottom. Warmup is 10% of steps. Checkpoints are decoded every 10% of steps. Token counting is stated (source + target, non-pad, same as the benchmark) | §6 |
| **B2** composite score can be won by a fast, low-quality model | 10-criterion weighted rank score | **Composite score and tournament removed.** Each dimension is reported separately, Pareto fronts are drawn, and each ablation has a pre-stated decision rule | §8, §10 |
| **M3** QQP split ambiguous and biased (key order) | Component-key-order fill | QQP removed. All carving uses a **salted SHA-1 of a normalized group key**, ordered by hash value, never by key. The group key is the canonical MR, so a group never crosses splits | §2 |
| **M4** param targets conflict | 9.5M ± 5%, shrink-FFN-or-depth | D2 adopted: ±3% of the minimal CEPR-Net reference, matched by changing **FFN width only**, with FLOPs, A and latency reported separately | §9 |
| **M5** AR comparison unfair | No KV cache, beam 4 as main row, KD mismatch, thread count chosen from training | KV cache plus an equivalence unit test. **Greedy** in the main row, beam 4 in a separate row. Same raw data for everyone. Same lr grid size. Same selection rule. Fixed pinned threads, plus a per-system-best supplementary row | §7 |
| **M6** selection and scoring on the same set, with different criteria | val_small used for both; AR selected on loss, NAR on BLEU | Disjoint, fixed **val_select** (200 MRs) and **val_eval** (347 MRs). Every model's checkpoint is chosen by **val_select sacreBLEU from actual decoding** under its pre-registered selection decoder | §2.4, §7 |
| **M8** (METH part) slots 4–7 undefined | Empty rows | Every arm has an exact run id and config (§5). Disagreement-guided re-masking is now the central refinement policy, and the learned stop head is ablation G | §5 |
| **M9** token budget vs wall-clock cap inconsistent | Both, whichever came first | **Fixed token budget only, no wall-clock cap.** Heavier models take longer, and the runtime estimate is recorded before launch | §6.2 |
| **M10** strong baselines missing | — | Deep-encoder/shallow-decoder AR (6-1, param-matched) added as R15. GLAT is **deferred** to the reserve list (R20) because D3 fixes the four baselines and the budget is full. Flagged as only partly resolved | §5, §6 |
| m3 S/T_max = 128 | — | Per-task **S_max = 64, T_max = 48**, from measured length samples. Flagged for architecture v0.2 | §1.4, §15 |
| m4 special tokens and vocab restriction | 6 tokens incl. `<sep>` | One list of 5 tokens. NAR canvases mask PAD/MASK/BOS/EOS/UNK | §3 |
| m6 robustness criterion | ARCH used Δ ≤ seed std | One criterion used everywhere: §10.1 (two-level bootstrap CI excludes 0 **and** Δ > max(2σ, X)) | §10, §11 |
| m8 tokenizer leakage | Ambiguous "train split" | BPE trained on the **post-split, post-leakage-filter train partition** only | §3 |
| m9 near-duplicate check one-directional, 0.5% tolerance | src-vs-src only | All four field combinations (MR–MR, MR–ref, ref–MR, ref–ref) against every evaluation split. **Every** near-duplicate is removed from train, with no tolerance | §2.3 |
| m10 KD details | — | KD is optional (D7, reserve R19). The teacher is trained on the same train partition, the length filter is re-applied after distillation, and teacher SER/copy-rate are reported first | §5.4 |
| m11 divergence definition | val loss > best + 10% | Divergence = NaN/inf loss, or train loss > 3× its running median over 200 steps for 50 consecutive steps | §6.4 |
| m12 Holm family size; seed averaging in bootstrap | "≈20" | Confirmatory family has exactly **m = 8** comparisons (§11.3). Two-level (seed × MR) bootstrap for finalists | §11 |
| m13 T used for iterations | — | Iterations are always **I**. T is target length | throughout |
| m1, m2, m5, m7, m14–m16 | ARCH / LIT findings | Not methodology items. They are owned by the architecture and literature documents. m7 (gate init) affects A2 only if A2(iii) is used; the active mechanism is A2(i) | — |
| Review "missed items" | — | Target/EOS conventions (§3); T̂ clamped to T_max (§4.3); threads frozen before any run, `num_workers=0` (§6.3); evaluation cost budgeted (§6.5); non-communicating ensemble control (§5.3, inference-time) | as listed |
| Literature review §9 (coordinator, 2026-12-30) | — | Signals evaluated as error detectors on the model's **own drafts** (AUROC/AUPRC plus rejection/retention curves). Margin and inter-iteration change added as signals. Policies compared as controllers at matched forward passes, with re-masked-changed / wrong→right / right→wrong fractions. Inter-branch JSD logged over training. Aleatoric/epistemic decomposition reported. MC-dropout (R22) and the independent ensemble are optional controls at the bottom. All inference-only; the budget is unchanged (absorbed in R09/R13 eval) | §5.2, §5.3, §6.4, §13 |
| D5 dataset license | QQP (unclear, non-commercial) primary; WikiAuto/ASSET (BY-NC) secondary | **One primary dataset: E2E NLG (original release), CC BY-SA 4.0**, verified from the authors' official repository | §1 |

---

## 0. Hardware and software envelope

| Item | Value |
|---|---|
| CPU | Intel i7-1360P: 4 P-cores + 8 E-cores, 16 threads, AVX2, no native bf16 (bf16 autocast unusable; fp32 only) |
| RAM | 15.7 GB total, **about 2.4–2.5 GB free** (`experiments/reports/cpu_benchmark.json`, `environment.json`) |
| Measured training throughput | 708 / 830 / 865 / 902 tok/s at 4 / 8 / 12 / 16 threads. Reference model `nn.Transformer` 4+4, d=256, FFN 1024, V=8000 untied head, 11.48M params, batch 32 × (32 src + 32 tgt), fwd+bwd+AdamW. **Tokens counted = source + target** (`cpu_benchmark.py`: `batch*seq*2`) |
| Run-to-run noise | 1–6% (`docs/research_log.md`) |
| Python / torch | 3.11.9 / 2.11.0+cpu |
| Installed | datasets 2.19.1, transformers 4.40.2, tokenizers 0.19.1, sentence-transformers 5.1.0, rouge_score, nltk, numpy, scipy, pandas, psutil |
| To install in Stage 3/4 (not now) | `sacrebleu`. Optional: `bert_score` (finalists only), `language_tool_python` (decided in Stage 4) |

RAM rule: training, decoding and each metric model run in **separate processes, one at a time**. At most one metric model (MiniLM ≈ 0.1 GB, distilgpt2 ≈ 0.35 GB, distilbert ≈ 0.3 GB resident, estimates) is loaded at any moment. Nothing else runs while training or latency benchmarks are in progress.

---

## 1. Dataset: one primary dataset with a verified permissive license (D5)

### 1.1 Decision

**Primary and only benchmark dataset: E2E NLG Challenge dataset, original release v1.0.0** (Novikova, Dušek & Rieser, SIGDIAL 2017). The task is meaning representation (MR) → restaurant description in English.

- **License: Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0).** Verified 2026-12-30 from the authors' official repository README, section "License": *"Distributed under the Creative Commons 4.0 Attribution-ShareAlike license (CC4.0-BY-SA)"*.
  - Primary source: https://github.com/tuetschek/e2e-dataset/blob/ab0d967dd5729ce455ef14ba9ffafc456a335264/README.md (commit `ab0d967dd5729ce455ef14ba9ffafc456a335264`, 2018-01-25, which is the repo HEAD on 2026-12-30)
  - License text: https://creativecommons.org/licenses/by-sa/4.0/legalcode
  - Paper: https://arxiv.org/abs/1706.09254
  - HF mirror card (secondary, agrees): https://huggingface.co/datasets/tuetschek/e2e_nlg (`license: cc-by-sa-4.0`, sha `1b8962d197d195ee7e9700c2b9272fcfd964fb08`)
- **Source files** (no login needed; plain GitHub raw, pinned to the commit):
  `https://raw.githubusercontent.com/tuetschek/e2e-dataset/ab0d967dd5729ce455ef14ba9ffafc456a335264/{trainset.csv, devset.csv, testset_w_refs.csv}` (9.3 MB, 1.2 MB, 1.3 MB). The SHA-256 of each file is recorded in Stage 4 and checked on every load. Columns: `mr`, `ref`. One row per (MR, reference), and an MR repeats once for each of its references.
- **Official splits** (from Dušek et al. 2020, arXiv 1901.07931, Table 3; row counts agree with the HF card):

  | Split | MRs | references (rows) | refs/MR |
  |---|---|---|---|
  | train | 4,862 | 42,061 | 8.7 |
  | dev | 547 | 4,672 | 8.5 |
  | test (with refs) | 630 | 4,693 | 7.4 |

  Test MRs overlap neither train nor dev, even with restaurant names removed (Dušek et al. 2018, *Findings of the E2E NLG Challenge*, arXiv 1810.01170). We re-check this ourselves (§2.3). Test MRs are longer and more complex than train MRs (same source, and also visible in our sample below), which is a known, documented distribution shift.

**Why E2E (summary of §1.3):**
- (i) **License clarity (decisive).** The data was created entirely by the authors through crowdsourcing, has no upstream corpora, and carries an explicit data license stated by the data creators in the official repository.
- (ii) **Suitable for NAR.** The output is strongly conditioned on the input (content selection from a slot set), which reduces target multimodality compared with open-ended generation. Targets are short (measured below), and there are ~8 references per MR, so multi-reference BLEU is more stable.
- (iii) **Established metrics.** BLEU/NIST/METEOR/ROUGE-L/CIDEr come from the challenge, and slot error rate (SER) is an exact, task-specific semantic metric.
- (iv) Public test references, so test is a true held-out set that is used once.
- (v) Used as a benchmark for non-autoregressive / diffusion text models (e.g. Diffusion-LM, Li et al. 2022, *from memory; to be confirmed by the literature agent*).
- (vi) Small download (~12 MB), no login.

### 1.2 Attribution and ShareAlike obligations

- **Attribution.** Every report and paper cites Novikova et al. (2017), names the license with a link, and states the modifications we make (normalization, filtering, the val_select/val_eval split of the official dev set).
- **ShareAlike.** This applies to *adapted material that we share*: processed splits, filtered files, distilled targets. **We do not redistribute any data.** The repository contains only scripts that download from the pinned source URLs. If processed data is ever shared, it must be released under CC BY-SA 4.0 with attribution.
- **Model weights.** Whether trained weights count as "adapted material" is legally unsettled. No weights trained on E2E are published without the owner's decision. If they are released, the release notes give the attribution and the license of the training data. Commercial use is not restricted by BY-SA, so D5's research-use condition is satisfied.
- No personal data: the content is synthetic restaurant attributes and crowd-written descriptions.

### 1.3 Candidates compared

Facts were checked on 2026-12-30 via the HF Hub API, the datasets-server, GitHub API/README files, and samples. "Sample" length statistics use 2,190 train rows (4 byte-range chunks of `trainset.csv`) and 1,780 dev/test rows, or 400 CommonGen rows. They are **estimates**.

| Criterion | **E2E NLG (original)** | CommonGen (`allenai/common_gen`) | Tatoeba MT (`Helsinki-NLP/tatoeba_mt`, Tatoeba-Challenge) | DART (`Yale-LILY/dart`) | E2E cleaned (`GEM/e2e_nlg`) |
|---|---|---|---|---|---|
| License (primary source) | **CC BY-SA 4.0**, authors' repo README (verified) | MIT: repo `INK-USC/CommonGen` LICENSE file (an MIT software license, "Copyright 2020 USC INK Lab") and HF card. Verified. Training targets are largely captions taken from other corpora (image/video caption datasets), so the provenance of a blanket MIT grant over them is unclear | Tatoeba-Challenge README: dev/test "CC-BY 2.0 FR" (but the link points to *by-sa*/2.0/fr), **training data CC BY-NC-SA 4.0 (excluded by D5)**. The OPUS Tatoeba bitext (`Helsinki-NLP/tatoeba`, CC BY 2.0 FR) has no official splits and overlaps the Challenge test sets. Per-sentence attribution is expected by Tatoeba's terms | HF tag MIT, but DART incorporates WebNLG (whose GEM card tags CC BY-NC 4.0) and E2E (CC BY-SA), so the MIT tag conflicts with its sources | GEM loader takes train from `tuetschek/e2e-cleaning`, whose repo has **no license file and no license statement** (checked) |
| Login needed | No (GitHub raw) | No | **Yes**: `tatoeba_mt` is gated (`gated: auto`) | No | No |
| Official splits | train/dev/test, test refs public | train 67,389 / val 4,018 / test 1,497 rows, **test targets hidden**, so official val must serve as test and dev must be carved from train | Challenge dev/test only. Train from OPUS (NC) | yes | yes |
| Target length | ref words mean 19.3 (train sample), p95 31. BPE (sample-trained): tgt mean 22.5, **88% ≤ 32 and 99.7% ≤ 48 tokens** (train). Dev/test: mean 25.7, 98.5% ≤ 48 | target 9.5 words, p95 14 (sample). Very short | very short (≈ 6–10 words) | longer, multi-sentence | as E2E |
| References | ~8 per MR | ~4 per concept set (val) | mostly 1 (implicit multi-ref) | 1+ | ~8 per MR |
| NAR suitability | Constrained content and moderate multimodality | **Highly one-to-many** (3–5 concepts → any sentence). Worst case for NAR without KD | Standard NAT task (comparability), but the license/split problems above apply | Mixed sources | as E2E |
| Exact task metric | SER (slot error rate) | concept coverage | — | — | SER |
| Size | 42k pairs | 67k rows (~32k sets) | large | 62k | 33.5k |
| **Decision** | **Chosen** | Runner-up; rejected on provenance of the training captions and hidden test | **Rejected**: gated, NC training data, split/overlap problems | **Rejected**: license conflicts with its sources | **Rejected**: no license statement for the cleaned train |

Not considered further (license excluded by D5 or not verified): QQP (Quora ToS, unclear), WikiAuto/ASSET (BY-NC), WebNLG (HF GEM tag CC BY-NC 4.0), IWSLT/TED (BY-NC-ND, *not re-verified*), ViGGO (`GEM/viggo`, tag CC BY-SA 4.0, but small, ~5k train *from memory, not verified*).

**Known limitation of E2E:** the original references contain semantic noise (references that omit or add slots; Dušek et al. 2019, arXiv 1911.03905). This affects all models equally. We report the SER of the human references (§8.4) so that the noise floor is visible.

### 1.4 Preprocessing (deterministic, `src/data/e2e.py`)

1. Unicode NFKC, strip, collapse whitespace. Case and punctuation are kept.
2. **Source linearization:** the original MR string (`name[The Eagle], eatType[coffee shop], ...`) is kept verbatim after normalization, with its slot order as given.
3. Drop rows with an empty MR or ref. Drop exact duplicate (MR, ref) rows within a split.
4. **Canonical MR key** (used for grouping, hashing and overlap checks): parse `slot[value]` pairs, then lowercase, strip, sort by slot name and join as `slot=value;...`.
5. Length limits, applied after BPE on **train only**: src ≤ 64 and tgt ≤ 48 BPE tokens (sample estimate: drops ~0.3% of train). Evaluation splits are **never filtered**. Every model's output length is capped at T_max = 48 (NAR: T̂ clamped to [1, 48]; AR: at most 48 tokens plus `</s>`). Refs longer than 48 tokens (~1.5% of dev/test rows in the sample) therefore put a small, identical ceiling on every model, and this is reported.
6. Training examples are all (MR, ref) rows. Evaluation produces **one output per MR**, scored against all of that MR's references.

### 1.5 Synthetic debug task (unchanged in purpose)

`src/data/synthetic.py`, seed 0: copy / reverse / sort over 64 symbols, lengths 4–24, 20k/1k/1k. **Gate:** every decoder type (AR, NAT, CMLM, CEPR) must reach ≥ 99% exact match on copy and ≥ 95% on reverse (R01) before any real-data run. The synthetic task is never used for selection or reported outside the debug appendix.

---

## 2. Splits (M3, M6, D5)

### 2.1 Rules

- Official splits are used as they are: **train** = official train (after leakage filtering), **test** = official test (630 MRs).
- The only carving is of the **official dev** set into val_select and val_eval.
- Carving uses `h(key) = int(sha1(f"{SALT}|{key}".encode("utf-8")).hexdigest(), 16)` with `SALT = "cepr-e2e-v1.1-20261230"`, where `key` = the canonical MR (§1.4 step 4). Groups are **sorted by h**, never by key, file order or MR string. All references of an MR stay together.
- Python's `hash()` is never used.

### 2.2 Sizes (fixed)

| Split | Source | MRs | refs (approx.) | Role |
|---|---|---|---|---|
| train | official train minus leakage removals | ≤ 4,862 | ≤ 42,061 | training and BPE |
| **val_select** | the 200 dev MRs with the smallest h | **200** | ~1,700 | checkpoint selection, lr grid, threshold/τ tuning, logistic combination fit |
| **val_eval** | the remaining dev MRs | **347** | ~2,970 | every ablation, configuration and baseline comparison; validation study; latency |
| test | official test | **630** | 4,693 | **once per final model, Stage 9** |

The two validation sets are disjoint by construction and do not change after the reviewer accepts this document. If leakage filtering removes dev MRs, the removal is made before the hash ordering, and the realised sizes are recorded (expected: 0 removals).

### 2.3 Leakage and near-duplicate checks (`experiments/reports/leakage_e2e.json`)

1. **Exact canonical-MR overlap** between every pair of {train, val_select, val_eval, test}. Any train MR group that matches an evaluation MR is removed from train. Overlaps between dev and test are reported (expected 0).
2. **Delexicalized MR overlap** (`name` and `near` values replaced by placeholders). Reported only, since the restaurant domain reuses attribute combinations by design.
3. **Near-duplicates:** MinHash over character 5-grams, 128 permutations, Jaccard ≥ 0.9, then exact Jaccard confirmation. Run for **all four field combinations** (train MR vs eval MR, train MR vs eval ref, train ref vs eval MR, train ref vs eval ref) against val_select, val_eval and test. **Every flagged train row is removed. There is no tolerance threshold.** The count per combination is reported.
4. SHA-256 of every processed split file and of the tokenizer goes into every result JSON.

### 2.4 Use discipline

- val_select: every selection decision (checkpoint, lr, τ, θ, logistic weights, I*).
- val_eval: every comparison and decision rule (§10). It is never used to pick hyperparameters.
- test: evaluated exactly once per final model, after the configuration is frozen and committed (commit hash recorded). Any re-evaluation is a logged deviation.

---

## 3. Tokenization and target conventions

- One joint **byte-level BPE**, `tokenizers` 0.19.1, `vocab_size=4096`, `min_frequency=2`, `add_prefix_space=True`. It is trained on the MR strings and references of the **post-split, post-leakage-filter train partition only** (m8), in hash order. The realised vocabulary size V_real is recorded. If V_real < 4096 (a small-domain corpus), it is accepted, and the parameter reference (§9) is recomputed with V_real *before* any Stage-5 run.
- **Special tokens** (one list for every model; m4): ids 0–4 = `<pad>`, `<s>`, `</s>`, `<unk>`, `<mask>`. There is no `<sep>`.
- **Targets:** NAR targets are stored *without* `</s>`, and the length-head target is the number of BPE tokens. AR targets are `<s> y </s>`, so AR generates at most 48 + 1 tokens.
- **Vocabulary restriction:** at valid NAR canvas positions, `<pad> <s> </s> <unk> <mask>` are set to −∞. For AR, `<pad> <s> <unk> <mask>` are set to −∞.
- Metrics are computed on detokenized strings (`decode(skip_special_tokens=True).strip()`). The only exception is `rep_consec_bpe`.

---

## 4. Models and decoding settings

### 4.1 The four baselines (D3)

| Id | Model | Definition | Selection decoder (for checkpoints) | Reported decoders |
|---|---|---|---|---|
| B1 | **AR Transformer** | Same tokenizer, d_model and encoder (L_enc=3, no A2); 4 causal decoder blocks; params matched ±3% via decoder FFN width (D2). **Incremental KV cache** for self-attention plus cached cross K/V | greedy | **greedy (main row)**; beam 4 (separate row, quality and latency) |
| B2 | **Vanilla NAT** | Same encoder; single decoder of 4 blocks; length classifier; trained on fully masked canvases; one pass (I=1) | I=1, ℓ=1 | I=1, ℓ ∈ {1, 3} |
| B3 | **Mask-Predict (CMLM)** | Same; uniform-masking training; confidence re-masking with the linear schedule | I=4, ℓ=1 | I ∈ {1, 2, 4, 8}, ℓ ∈ {1, 3} |
| B4 | **CEPR-Net minimal** | Encoder L_enc=3 + **A2(i)** cross-encoder aggregation (the single first mechanism, D1); Config 1 parallel, **K=2 × L_b=2**, gate fusion; **per-branch auxiliary CE on** (λ_br=0.3), required so that each branch's p_k is a calibrated distribution for the disagreement signals; uniform masking; refinement policy = generalized JSD | I=4, ℓ=1, JSD policy | I ∈ {1, 2, 4, 8}, ℓ ∈ {1, 3}, all policies of §5.2 |

Main-comparison rows are **AR greedy** and **NAR ℓ=1**, the symmetric "no search" settings. Beam 4 (AR) and ℓ=3 (NAR) appear in a separate "with search" table and are never mixed into the main rows.

### 4.2 Refinement policies (inference-time; same checkpoint)

At pass t ≥ 1 with the linear schedule n_t = ⌊T̂(I−t)/I⌋ (computed per row from that row's T̂_b), the n_t positions with the highest **re-mask score** are re-masked:

| Policy | Re-mask score at position i |
|---|---|
| `conf` (control, Mask-Predict) | 1 − max_v p̄_i(v) |
| `jsd` (primary) | d_i = H(p̄_i) − (1/K) Σ_k H(p_k(·\|i)) |
| `argmax_dis` | share of branch pairs with different argmax |
| `entropy` | H(p̄_i) |
| `margin` | −(p̄_i(top1) − p̄_i(top2)) |
| `combo` | logistic-regression score on [conf, jsd], fitted on val_select token errors (§5.3) |
| `random` | uniform random (seeded) |

All policies update only re-masked positions, and scores of positions that are not re-masked are carried over (ARCH §6).

### 4.3 Length

T̂ = argmax of the length head, clamped to [1, 48]. With ℓ > 1, the top-ℓ lengths (each clamped) are decoded as a batch and selected by mean log-probability (CMLM rule).

---

## 5. Experiments

### 5.1 Ablations A–H (directive) mapped to run ids

| Ablation | Contrast | Arms | Cost type |
|---|---|---|---|
| **A / B** | no cross-encoder vs cross-encoder | **R11** CEPR K=2 *without* A2 (plain final-layer memory) vs **B4** (with A2(i)) | training (1 new arm) |
| **C** | single vs multiple parallel decoders | **R12** CEPR K=1 (A2 on, single decoder of 4 blocks, conf policy) vs **B4** K=2. Both are matched ±3% and have equal A at equal I. The K=2 model is reported with `conf` (isolates branching) and with `jsd` (branching + its signal) | training (1 new arm) |
| **D / E** | parallel decoding without vs with disagreement-guided refinement | B4 at **I=1** (D) vs B4 at I ∈ {2, 4, 8} with `jsd` (E); same weights | **inference only** |
| **F** | fixed vs adaptive refinement | *fixed*: linear schedule, fixed I. *adaptive*: re-mask {i : d_i > θ} (at least 1 position, at most the linear-schedule count), with per-sequence stop when no position exceeds θ or the output does not change, up to I_max = 8. θ is tuned on val_select (grid of 6 quantiles of d on val_select) | **inference only** |
| **G** | fixed vs learned stopping | *fixed*: fixed I. *heuristic*: no-change + confidence τ (ARCH §6; τ tuned on val_select). *learned*: stop head (d+2 params, stop-gradient input, ARCH §6) **trained post hoc on the frozen B4 checkpoint** (forward-only through the model, 0.6M tokens, R10), stop when q > 0.5 | inference + tiny head training |
| **H** | branch count K ∈ {1, 2, 3, 4} | K=1 = R12, K=2 = B4, **R16** K=3 and K=4 | training (2 new arms) |

- **Branch layout for H** follows architecture v0.2. The methodology requires (i) total params within ±3% of the reference by **decoder FFN width only**, (ii) reported A (decoder-block evaluations per sentence) and analytic FLOPs, and (iii) reuse of the R12 and B4 checkpoints. If v0.2 keeps K·L_b = L_dec = 4, K=3 cannot be expressed. H is then K ∈ {1, 2, 4}, recorded in the deviation log.
- **Stage 7 decoder configurations** (D1): hierarchical (Config 2), iterative unshared (Config 3), combined (Config 4). Each is 1 seed, trained under the same recipe as B4 (R17), and compared with B4 on val_eval as exploratory screening.

Every inference-time comparison (D/E, F, G, policies, validation study) is run on **each available seed of the same checkpoints** (B4 s1–s3, and K=3/4 s1). The paired difference per seed is the unit of the seed statistics (§11.2). These comparisons cost no training.

### 5.2 Refinement-policy comparison (core of D/E)

On B4 (3 seeds), for each I ∈ {2, 4, 8}: `conf` vs `jsd` vs `argmax_dis` vs `entropy` vs `margin` vs `combo` vs `random`. Policies are compared as **controllers at matched forward passes**: equal I on the same model means equal decoder-block evaluations A. Adaptive variants (F, G) are compared against fixed policies at equal *mean* A, and their A is reported. `random` is the floor and `conf` is the control.

Outputs per policy and I:
- sacreBLEU, chrF++, SER, mean passes and A;
- **edit dynamics**, aggregated over passes t ≥ 1:
  - the fraction of re-masked tokens whose prediction changes;
  - among re-masked tokens, the fractions **wrong→right** and **right→wrong**, with correctness judged against the designated reference r* on length-correct canvases (§5.3);
  - the net correction rate (wrong→right − right→wrong).

  A policy that re-masks many tokens which then do not change wastes passes. A high right→wrong rate means the controller damages correct tokens.

### 5.3 Disagreement-vs-error validation study (D4; Stage 6)

Every signal is evaluated as an **error detector on the model's own drafts**: the tokens the model actually produced, under its own decoding, not teacher-forced inputs.
- **Data:** val_eval. For each MR, one designated reference r* (smallest salted hash among its refs).
- **Draft settings:**
  - *Primary (D4):* the canvas length is forced to |r*| (length-correct canvases), and the model decodes its own draft on that canvas with the `conf` schedule at I=4.
  - *Secondary (fully own drafts):* predicted length T̂. A token is wrong if it is not matched in the minimum-edit-distance alignment to the closest reference (by token-level edit distance).
- **States:**
  - (a) the pass-0 draft (all positions scored);
  - (b) the pass-1 draft of an I=4 run (re-masked positions scored);
  - (c) the pass-2 draft of an I=4 run, needed for the inter-iteration signal (positions re-masked at pass 2 scored).
- **Error labels:**
  - strict e_i = 1[draft token ≠ r*_i] (primary);
  - lenient e'_i = 1[draft token differs from position i of every reference of length |r*|] (secondary, where such refs exist).
- **Signals (all inference-only, from the same forward passes):**
  - generalized JSD (epistemic);
  - argmax disagreement;
  - confidence of p̄ (1 − max p̄, control);
  - total entropy H(p̄) and margin of p̄ (top-1 − top-2);
  - **inter-iteration change**: whether the token flipped between the previous and current pass (states b, c; binary, so AUROC is computed with ties);
  - `combo`: logistic on [conf, JSD], fitted on val_select and evaluated on val_eval.
- **Uncertainty decomposition (reported per state):** total H(p̄_i) = aleatoric (1/K) Σ_k H(p_k(·|i)) + epistemic d_i (JSD). Reported as corpus means, as the epistemic share d/H, and as the AUROC of each part separately. This shows whether errors come with branch disagreement or with uncertainty that all branches share.
- **Metrics:**
  - AUROC and AUPRC (with the error base rate), with 95% CIs from a bootstrap clustered by MR (B = 1,000);
  - **rejection/retention curves:** token error rate among the retained tokens as the fraction retained goes from 100% to 10% (most-uncertain tokens rejected first), with the area under the curve, plus the oracle and random curves for reference;
  - pairwise Spearman correlations between all signals;
  - **incremental value of JSD beyond confidence:** AUROC of JSD *within* confidence deciles (averaged), and ΔAUROC(combo − conf).
- **Optional, costed controls (reserve, bottom of the priority list):** MC-dropout (8 stochastic passes of the K=1 model, R22, ≈ 0.5 h inference) and the independently trained ensemble (K=1 seeds 1+2, which is free once R14 has run).
- **Branch-collapse diagnostics:** mean JSD; linear CKA between branches against the seed-null CKA (ARCH §4.7); per-branch, fused and oracle accuracy. If JSD ≈ 0 or CKA ≥ the seed null, this is reported as a finding (D4) before any diversity mechanism is considered.
- **Run on:** B4 s1–s3 (main); K=3 and K=4 s1 (exploratory); and the **non-communicating ensemble** (K=1 seeds 1+2 averaged as two "branches"; unmatched, 2× params; inference-time, the control for "communication" in multi-branch claims; review missed item).

### 5.4 Optional experiments (reserve; only if budget remains, in this order)

- R18: B2 seeds 2–3.
- R19: **KD condition (D7).** The teacher is B1 s1 (trained on the same train partition). Distil train sources with beam 4, re-apply the length filter, report teacher BLEU/SER/copy-rate first, then retrain B1–B4 on distilled data (1 seed). All four use the same data condition.
- R20: GLAT single-pass NAT (M10).
- R21: AR + A2(i) (review M8 claim 1).

---

## 6. Budget (B1, M9, D6)

### 6.1 Throughput planning assumption

- **Measured:** 800 tok/s (planning midpoint of 708–902) for the 11.48M benchmark model, counting **source + target tokens** with no padding.
- **Scaling assumption (stated):** throughput ∝ 1 / N_eff, where N_eff = non-embedding parameters + one V×d output projection (input-embedding lookups cost no FLOPs, and the benchmark's untied head is counted once), plus the extra per-branch head work during training.
  - Benchmark: N_eff ≈ 7.37M + 2.05M = 9.42M.
  - B1/B2/B3/R12 (V=4096): ≈ 6.60M + 1.05M = 7.65M, giving ≈ 985 tok/s.
  - B4 K=2 with per-branch CE on ~50% of positions: ≈ 8.7M, giving ≈ 865 tok/s.
  - K=4: ≈ 9.8M, giving ≈ 770 tok/s.
- **Planning rates** apply a further ÷1.2 for padding (bucketed, ~1.15×) and periodic val_select decoding (~5%). In **non-pad tokens per second**: **800** for AR/NAT/CMLM/K=1, **700** for K=2 and the Stage-7 configs, **650** for K=3/4, and 850 for AR 6-1.
- **Stage 4 re-measures** the real models (one 50-step timing per model type at the frozen thread count). If any measured rate differs from these planning rates by more than 10%, the table is recomputed and rows are cut from the bottom **before** Stage 5. Token budgets are not changed. They are reduced uniformly for all models (and logged) only if the plan cannot fit even after cutting everything below priority 6.

### 6.2 Fixed budget and schedule (all models)

- **Token budget B = 6.0M non-pad (src+tgt) tokens per run.** E2E has ≈ 48 tokens per pair (sample-trained BPE: src ≈ 26, tgt ≈ 22.5, an estimate), so ≈ 2.0M tokens per epoch and B ≈ 3 epochs. **There is no wall-clock cap.** The pre-launch runtime estimate is written to the JSON.
- Batch: ≈ 2,048 non-pad tokens (length-bucketed, the same token count as the benchmark), giving ≈ 2,930 optimizer steps.
- AdamW (β = 0.9, 0.98; eps 1e-8; wd 0.01), **linear warmup for 10% of steps (≈ 293)**, then linear decay to 0 at the end of the budget. Dropout 0.1, label smoothing 0.1, grad-clip 1.0, fp32.
- **lr grid** (same size for every family; D3): {4e-4, 8e-4, 1.6e-3}. Each grid run uses 1.2M tokens (20% of B) with the same schedule shape. Families: AR (grid on B1), single-decoder NAR (grid on B3; B2 uses B3's lr), CEPR (grid on B4; all CEPR variants and Stage-7 configs use it). lr is chosen by the same rule as checkpoints (§7). A best lr at the grid edge is reported as a limitation. The grid is not extended, because extending it for one family would break equal grid size.
- Checkpoints and val_select decoding every 10% of steps (10 decodes plus the final step).

### 6.3 Determinism

Threads are frozen before **any** run, including synthetic: `torch.set_num_threads(T*)` (T* = 16 from the benchmark unless the Stage-4 re-measure on the real models differs), `set_num_interop_threads(1)`, `OMP_NUM_THREADS=T*`, and `num_workers=0`. Seeds control init, dropout, masking and batch order. One training process at a time.

### 6.4 Run table (priority order; cut from the bottom)

Hours = training tokens / planning rate + evaluation (§6.5). "Cum." is cumulative in priority order.

| Pri | Run id | Stage | Model / content | Seeds | Tokens per run | Train h | Eval h | Total h | Cum. h |
|---|---|---|---|---|---|---|---|---|---|
| 0 | R00 | 5 | Data download, normalization, leakage report, BPE | — | — | — | 0.30 | 0.30 | 0.3 |
| 0 | R01 | 5 | Synthetic gate, 4 decoder types | 1 each | 0.25M | 0.35 | — | 0.35 | 0.6 |
| 1 | R02 | 5 | lr grid AR (B1 arch) | 3 lr | 1.2M | 1.25 | 0.09 | 1.34 | 2.0 |
| 1 | R03 | 5 | lr grid NAR family (B3 arch) | 3 lr | 1.2M | 1.25 | 0.09 | 1.34 | 3.3 |
| 1 | R04 | 5 | lr grid CEPR family (B4 arch) | 3 lr | 1.2M | 1.43 | 0.09 | 1.52 | 4.8 |
| 2 | R05 | 5 | **B1 AR** (greedy + beam rows) | s1 | 6M | 2.08 | 0.20 | 2.28 | 7.1 |
| 2 | R06 | 5 | **B2 Vanilla NAT** | s1 | 6M | 2.08 | 0.10 | 2.18 | 9.3 |
| 2 | R07 | 5 | **B3 Mask-Predict** | s1 | 6M | 2.08 | 0.20 | 2.28 | 11.6 |
| 2 | R08 | 5 | **B4 CEPR-min** | s1 | 6M | 2.38 | 0.20 | 2.58 | 14.2 |
| 3 | R09 | 6 | Validation study + D/E + F + policies on B4 s1 (inference) | — | — | — | 0.60 | 0.60 | 14.8 |
| 3 | R10 | 6 | G: learned stop head on frozen B4 s1 | — | 0.6M fwd | 0.08 | 0.10 | 0.18 | 15.0 |
| 4 | R11 | 8 | **A**: CEPR K=2 without A2 | s1 | 6M | 2.38 | 0.20 | 2.58 | 17.5 |
| 4 | R12 | 8 | **C / H(K=1)**: CEPR K=1 | s1 | 6M | 2.08 | 0.20 | 2.28 | 19.8 |
| 5 | R13 | 5 | Finalist seeds: B4, B3, B1 (incl. R09/R10 studies on B4 s2–s3) | s2, s3 | 6M | 13.10 | 1.50 | 14.60 | 34.4 |
| 6 | R14 | 8 | Seeds for A and C: R11, R12 (+ non-communicating ensemble) | s2, s3 | 6M | 8.93 | 0.80 | 9.73 | 44.1 |
| 6.5 | R15 | 5 | AR deep-enc/shallow-dec 6-1, enc FFN widened to match ±3% (M10) | s1 | 6M | 1.96 | 0.20 | 2.16 | 46.3 |
| 7 | R16 | 8 | **H**: K=3, K=4 (+ validation study) | s1 each | 6M | 5.13 | 0.50 | 5.63 | 51.9 |
| 8 | R17 | 7 | Stage 7: hierarchical, iterative, combined | s1 each | 6M | 7.14 | 0.75 | 7.89 | **59.8** |
| — | *budget line ≈ 60 CPU-h* | | | | | | | | |
| 10 | R18 | 5 | B2 seeds 2–3 (reserve) | s2, s3 | 6M | 4.17 | 0.20 | 4.37 | 64.2 |
| 11 | R19 | — | KD condition, D7 (reserve) | s1 | 6M ×4 + distil | ≈ 9.5 | 0.6 | ≈ 10 | — |
| 12 | R20/R21 | — | GLAT; AR+A2 (reserve) | s1 | 6M | ≈ 2.2 each | — | — | — |
| 13 | R22 | 6 | MC-dropout uncertainty control on R12 s1 (inference only, reserve) | — | — | — | 0.5 | 0.5 | — |

**Totals for Stages 5–8 (inside the line): Stage 5 = 30.9 h, Stage 6 = 0.8 h, Stage 7 = 7.9 h, Stage 8 = 20.2 h; total = 59.8 CPU-h** (≈ 53.7 h training, ≈ 6.1 h evaluation/data). Stage 9 test evaluation (≈ 15 checkpoints plus ensemble rows, ≈ 2 h) is outside this budget.

**Execution vs cut order.** Runs execute in stage order (5 → 6 → 7 → 8), but before each stage the remaining budget is recomputed from measured hours. Any unexecuted row with lower priority than what is affordable is dropped, lowest priority first. Of the 59.8 h, 15.0 h (priorities 0–3) deliver the four baselines and every inference-time study.

### 6.5 Evaluation cost (CPU estimates, val_eval = 347 MRs)

| Item | Estimate | Note |
|---|---|---|
| Decoding one config (NAR I ≤ 8, ℓ=1, bs 32) | 10–30 s | ℓ=3 ×3 |
| AR greedy decode, bs 32 | ~30 s; beam 4 ~2 min | KV cache |
| Latency bs=1: 347 × ≥ 5 repeats | ~30 s (NAR I=1) to ~2 min (AR greedy) per config | plus 20-batch warm-up |
| distilgpt2 PPL (82M) | load ~15 s + ~20 s for 347 outputs; refs scored once | separate process |
| MiniLM-L6 embeddings (22M) | ~15 s for hyps; ~3k refs embedded once and cached | separate process |
| BERTScore distilbert (66M), finalists only | ~2–3 min per system (≈ 2,970 hyp-ref pairs, max over refs) | optional |
| LanguageTool | needs ~200 MB download + JVM ~0.5–1 GB RAM | test-only, finalists, if Stage 4 shows it fits in RAM |
| Full standard eval per checkpoint | ≈ 10–15 min | budgeted at 0.2 h |
| CEPR inference-study sweep (6 policies × 3 I + F/G variants, ~25 configs, latency for selected ones) | ≈ 0.4–0.6 h per seed | in R09/R13 |

---

## 7. AR fairness protocol (M5, D3)

1. **KV cache:** incremental self-attention K/V cache and cross K/V cached once. A unit test checks that cached and uncached greedy outputs are token-identical and that logits agree within 1e-5 on 50 inputs. The AR model is not benchmarked until this passes.
2. **Main comparison: AR greedy.** Beam 4 (length penalty 1.0) is reported in a separate row, for quality and latency, and never enters Pareto fronts or decision rules.
3. **Same data condition:** raw E2E for all four. KD only in R19, where all four are retrained.
4. **Same tokenizer, same T_max, same token budget, same schedule shape, same lr grid size (3), same evaluation code.**
5. **Same selection rule for every model:** the checkpoint (out of the 10 periodic plus final) and the lr with the **highest val_select sacreBLEU under the model's pre-registered selection decoder**: AR greedy; NAT I=1, ℓ=1; CMLM and all CEPR variants I=4, ℓ=1 (CEPR with `jsd`, K=1 with `conf`). Ties (within 0.1 BLEU) go to the earlier checkpoint. The selection decoder is fixed now and is not tuned.
6. **Latency settings:** identical thread count and protocol (§8.6). AR also gets a per-system-best thread row, as every model does.
7. **Param matching:** AR within ±3% of the reference via decoder FFN width. Analytic FLOPs per sentence are reported at the actual generated length (AR: T+1 steps including `</s>`).

---

## 8. Evaluation dimensions (no composite score; B2, D8)

Each dimension is reported separately, per model and per decoding setting, on val_eval (and on test once, in Stage 9). Results are mean ± sample std over seeds where 3 seeds exist.

### 8.1 Quality
- **sacreBLEU** (`BLEU()`, 13a, case-sensitive, multi-reference with refs padded by `None`; signature stored). This is the primary quality metric.
- **chrF++** (`CHRF(word_order=2)`, multi-ref).
- ROUGE-L (max over refs, `rouge_score`, stemmer).
- Calibration row: our metrics computed on the official TGen baseline outputs (`baseline-devel-output.tsv` in the E2E v1.0.0 release) and reported next to the challenge's published dev numbers. Exact agreement is not expected, because the challenge's `e2e-metrics` tokenizes differently. The official `e2e-metrics` (BLEU/NIST/METEOR/ROUGE-L/CIDEr) is run on test only, if it can be installed in Stage 4 without breaking the environment.

### 8.2 Semantic preservation
- `sim_ref`: max cosine (all-MiniLM-L6-v2, normalized) between the output and each reference.
- `sim_src`: cosine between the output and the MR rendered as text (`name: X; food: Y; ...`). Reported, **never used alone** (D8).
- **Copy-rate diagnostic** (always reported next to `sim_src`): the share of outputs whose normalized character-level similarity to the linearized MR is ≥ 0.8, and the share of outputs that consist only of slot values.
- Slot recall from the SER matcher (§8.4).

### 8.3 Grammatical quality
- **distilgpt2 perplexity** (fixed model, per-sentence scoring with BOS prefix; corpus PPL and median). Also `ppl_ref` on the references and `ppl_ratio`. Empty outputs are counted separately.
- Repetition: `rep_consec_word`, `rep_consec_bpe`, `rep_sent_frac`; also distinct-1/2 and `mean_len_ratio`.
- Optional: LanguageTool errors per 100 words (GRAMMAR, PUNCTUATION, CONFUSED_WORDS), finalists on test only, if it fits in RAM (Stage 4 decision).

### 8.4 Exact task metric: slot error rate
- **SER = (missing + wrong + added slots) / total MR slots**, computed with our own rule-based slot matcher (`src/eval/e2e_ser.py`). It is written from the method description in Dušek et al. (2019). Their script is in a repository without a license, so it is not copied.
- The matcher is validated by (a) the SER of human references on dev (the noise floor) and (b) a manual check of 50 system outputs, with the agreement rate reported.
- Also reported: exact match vs any ref (`EM_norm`, informational).

### 8.5 Efficiency
- **Latency bs=1:** median ms per sentence over val_eval in fixed order.
- **Throughput bs=32:** consecutive, unsorted inputs; sentences/s and output tokens/s.
- **Protocol:** end-to-end (strings in → strings out). Fresh subprocess per model, `inference_mode`, fp32. 20 warm-up batches. **≥ 5 repeats, median reported (IQR also)**. Process affinity pinned to the P-cores (logical CPU ids identified in Stage 4). **Fixed 4 threads** for the main rows, plus a supplementary per-system-best over {1, 2, 4, 8}. AC power, fixed power plan, background CPU load < 5% checked and logged before each run, nothing else running.
- **Iterations:** sequential decoder invocations (AR: generated length + 1; NAR: passes actually used, mean per sentence for adaptive policies), **A** = decoder-block evaluations per sentence, and analytic FLOPs per sentence at the iterations used (D2).
- **Params:** total trainable (tied counted once) and non-embedding; the Δ% to the reference.
- **Peak RSS:** `psutil` peak working set in the benchmark subprocess, minus the post-import baseline. Training peak RSS is also recorded.

### 8.6 Pareto fronts
Fronts are drawn over (sacreBLEU, bs=1 latency), (sacreBLEU, bs=32 throughput), (sacreBLEU, params) and (SER, latency), using main-row settings, seed means and ±1 std bars. Points that are not on the front but whose BLEU CI overlaps a front member at equal or lower cost are marked "statistically on the front". The report names the best model on each single dimension. **No weighted or ranked aggregate is computed anywhere.**

---

## 9. Parameter matching (D2, M4)

- **Reference:** the minimal CEPR-Net (B4). The exact count is fixed by architecture v0.2. Estimate with ARCH §8.2 formulas at d=256, h=4, d_ff=1024, V=4096, S_max=64, T_max=48, L_enc=3, K=2×2: **7,679,292** (non-embedding ≈ 6.60M).
- Every model in a comparison: **total trainable params within ±3%** (tied embeddings counted once). Matching is done by changing **FFN width only**: decoder FFN for decoder-side arms (B1, B2, B3, R12, R16, R17), encoder FFN for encoder-side arms (R11, R15). Depth and d_model stay fixed except where depth *is* the treatment (R15, which is matched by widening the encoder FFN to about 1,280; exact value logged).
- Estimated unmatched deltas: B1 AR −0.18%, B2/B3 −0.02%, R11 −0.0001%. All are inside the band without any adjustment.
- `src/models/param_budget.py` prints exact counts. A run outside ±3% refuses to start unless it is declared **unmatched** with its count and Δ% (e.g. the non-communicating ensemble, 2×).
- Compute is reported separately, never folded into matching: analytic FLOPs at the iterations used, A, and measured latency.

---

## 10. Decision rules (pre-registered)

### 10.1 Definitions
- **ΔQ** = seed-mean difference in val_eval sacreBLEU (treatment − control), main-row decoders.
- **σ_seed** = pooled sample std of val_eval sacreBLEU over the 3-seed finalists B1, B3, B4 (√ of the mean of the three variances; 6 df). It is the yardstick for *training-arm* comparisons and for 1-seed screening rows.
- **σ_Δ** = sample std over seeds of the *per-seed paired difference* on the same checkpoints. It is the yardstick for *inference-time* comparisons.
- **X = 1.0 BLEU** (minimum effect of interest for training arms); **x = 0.5 BLEU** (for inference-time contrasts, which have lower noise).
- **SER guard:** a change is not "retained" if it worsens SER by more than 1.0 percentage point.
- **Robust** = the 95% CI of a two-level bootstrap (§11.2) excludes 0 **and** the effect clears the threshold in the rule. This replaces ARCH's "Δ ≤ seed std" (m6).
- Latency costs are relative changes in bs=1 median latency **and** bs=32 throughput. The rule applies to the worse of the two.

### 10.2 Rules

| Ablation | Retain the component/setting if (on val_eval) | Otherwise |
|---|---|---|
| **A/B** cross-encoder (B4 vs R11; 3 seeds each) | ΔQ > max(2σ_seed, X), robust, SER guard met, latency cost ≤ 5% | Reported as "no measurable benefit at this scale". If ΔQ < −max(2σ_seed, X) (robustly), reported as harmful |
| **C** multiple vs single decoder (B4 vs R12; 3 seeds each) | (a) ΔQ > max(2σ_seed, X) at ≤ 10% latency cost, robust; **or** (b) non-inferior (ΔQ ≥ −X, robust lower CI bound ≥ −X) **and** disagreement is retained under D4 (so branches are needed for the signal) | Single decoder preferred; multi-branch reported as not justified |
| **D/E** refinement vs none (B4, I=1 vs I*) | I* = the smallest I ∈ {2, 4, 8} whose val_select BLEU is within 0.5 of the best I. Retain refinement if ΔQ(I* − I=1) > max(2σ_Δ, x) on val_eval, with the same sign on all 3 seeds. Its latency is always reported against AR greedy | One pass (I=1) recommended. Refinement reported as not worth its cost |
| **Disagreement policy** (`jsd` vs `conf`, D4) | Both hold: (1) validation, on primary own-draft length-correct canvases at state (a) pass 0 with the strict label: AUROC(JSD) − AUROC(conf) > max(2σ_Δ, 0.02), **or** AUROC(combo) − AUROC(conf) > max(2σ_Δ, 0.02), with the same sign on 3 seeds; and (2) end-to-end: at I*, BLEU(`jsd` or `combo`) − BLEU(`conf`) > max(2σ_Δ, x), same sign on 3 seeds, with the SER guard met | `conf` is the refinement policy. The disagreement result is reported as negative (a reportable outcome) |
| **F** adaptive vs fixed | (a) adaptive is non-inferior (ΔQ ≥ −x, all seeds) with ≥ 20% fewer mean passes (or ≥ 20% lower bs=1 latency) than fixed I*; **or** (b) ΔQ > max(2σ_Δ, x) at ≤ the mean passes of fixed I* | Fixed schedule kept |
| **G** learned vs fixed/heuristic stopping | Learned stop is non-inferior to the better of {fixed I*, heuristic} (ΔQ ≥ −x, all seeds) **and** uses ≥ 15% fewer mean passes than it; **or** ΔQ > max(2σ_Δ, x) at equal or fewer passes | The better of fixed/heuristic is kept |
| **H** K ∈ {1, 2, 3, 4} (1 seed for K=3/4) | Chosen K = the smallest K whose val_eval BLEU is within max(2σ_seed, X) of the best K. K=3/4 results are **screening only** (§11.4) | — |
| **Stage 7 configs** (1 seed) | A config is flagged "promising" if ΔQ vs B4 s1 > max(2σ_seed, X) at ≤ 10% latency cost, with the paired bootstrap CI excluding 0. **No retention claim without 3 seeds**, which are not budgeted | Parallel (B4) stays the default |
| **Baselines** (B4 vs B1/B2/B3) | Confirmatory comparisons in the Holm family (§11.3). B4 "beats X" only if ΔQ > max(2σ_seed, X), robust and Holm-adjusted. Speed claims follow the vision document: only at bs=1 **and** bs=32 against KV-cached greedy AR | — |

---

## 11. Statistics

### 11.1 Unit and bootstrap
- The resampling unit is the **MR** (one output per MR, scored against all its references). Corpus metrics (BLEU, chrF++, SER, distinct-n) are recomputed on each resample.
- B = 1,000, percentile 95% CI, fixed seed 12345.
- **Paired bootstrap** (identical MR indices for both systems) for every screening comparison. Report Δ, its CI and the one-sided p.

### 11.2 Seeds (finalists)
- 3 seeds {1, 2, 3}; mean ± sample std (ddof = 1).
- **Two-level bootstrap** for 3-seed comparisons (m12): each resample draws seeds with replacement per system, then MRs with replacement, and recomputes the metric difference of the seed means. The seed-level paired differences are also listed.
- For inference-time comparisons on the same checkpoints, the per-seed paired difference is computed first, then its mean, σ_Δ and sign consistency.

### 11.3 Confirmatory family (Holm–Bonferroni, exactly m = 8)
1. B4 vs B3 (BLEU)
2. B4 vs B2 (BLEU)
3. B4 vs B1 greedy (BLEU)
4. A2 vs no A2 (B4 vs R11)
5. K=2 vs K=1 (B4 vs R12)
6. AUROC(JSD) vs AUROC(conf)
7. `jsd` vs `conf` refinement BLEU at I*
8. I* vs I=1 (B4)

Holm is applied to the two-level-bootstrap p-values. Everything else (F, G, H, Stage 7, policies other than `jsd`, beam/ℓ=3 rows, latency comparisons) is **exploratory** and labelled as such.

### 11.4 What 1-seed screening can and cannot show
- **Can:** detect differences that are large relative to MR-sampling noise (the paired bootstrap), rank arms coarsely, and rule out gross failures (divergence, collapse, copying).
- **Cannot:** separate a real effect from training randomness. The paired bootstrap captures only evaluation-set sampling, not seed variance. A 1-seed Δ smaller than 2σ_seed (σ_seed borrowed from the finalists, an assumption that variance is similar across arms) is labelled **inconclusive**, whatever its bootstrap p-value. Even a larger 1-seed Δ is called "promising", never "established".
- With 3 seeds, σ itself is uncertain (its 95% CI is ≈ 0.52× to 6.3× the true value; χ²₂). Rules therefore use the pooled σ_seed (6 df, ≈ 0.64× to 2.2×) and a fixed minimum effect X.
- **Precision:** with 347 MRs, the bootstrap SE of BLEU is *expected* to be of the order of 1 BLEU and lower for paired differences (estimate). Stage 5 reports the realised SEs and the minimum detectable effect. The thresholds are **not** changed after seeing them.

### 11.5 Limits of CPU-scale results
- About 7.7M params and ≈ 3 epochs: rankings may change with scale or longer training. Learning curves (val_select BLEU vs tokens) are reported.
- E2E is one English, single-domain data-to-text task, so there is no claim of generality to MT or open-ended generation. Numbers are not comparable to published WMT NAT results.
- Latency is specific to this hybrid-core laptop CPU, fp32, PyTorch eager. GPU behaviour is not measured.
- Automatic metrics only, including the fluency proxies (distilgpt2 PPL, optional LanguageTool) and our own SER matcher. There is no human evaluation.

---

## 12. Training stability (reported, not scored)
- **Divergence** = NaN/inf loss, or train loss > 3× its running median over the last 200 steps for 50 consecutive steps (m11). Rising val loss under label smoothing is **not** divergence.
- Loss spikes per 1k steps (train loss > 1.5× the 200-step median) and gradient-norm percentiles.
- A diverged run is reported, not silently re-run. One re-run with the next seed is allowed and logged.

---

## 13. Tracking: experiment ids, layout, results JSON

- **Experiment id:** `{YYYYMMDD}-e2e-{run_id}-{model}-s{seed}-{gitsha7}`, generated by the script. A **dirty tree refuses to start** except in `--debug`, where `-dirty` is appended and `git.dirty = true`.
- Layout:
  - `experiments/results/<exp_id>.json`;
  - `experiments/logs/<exp_id>.log` and `_train_curve.csv` (step, tokens, train_loss, lr, grad_norm, val_select_bleu, and for K ≥ 2: mean pairwise inter-branch JSD, mean generalized JSD, per-branch accuracy, gate usage entropy). These are measured at every val_select decode, at pass 0 on val_select, for **collapse detection over training**;
  - `experiments/results/<exp_id>_outputs/{val_select,val_eval,test}.jsonl` (per-MR outputs, per-sentence metrics, and per-token signals for the validation study);
  - `checkpoints/<exp_id>/best.pt` (SHA-256 in the JSON).
- One JSON per (checkpoint, decoding setting) evaluation, linked to its training JSON by `train_exp_id`.

```json
{
  "schema_version": 2,
  "exp_id": "20270110-e2e-R08-cepr_k2-s1-a1b2c3d",
  "train_exp_id": null,
  "run_id": "R08", "stage": 5, "priority": 2, "ablation": "baseline_B4",
  "created_utc": "2027-01-10T03:12:44Z",
  "git": {"commit": "<full 40-char sha>", "dirty": false, "diff_sha256": null},
  "dataset": {
    "name": "e2e_nlg_original", "source_commit": "ab0d967dd5729ce455ef14ba9ffafc456a335264",
    "license": "CC-BY-SA-4.0",
    "license_url": "https://github.com/tuetschek/e2e-dataset/blob/ab0d967dd5729ce455ef14ba9ffafc456a335264/README.md",
    "raw_file_sha256": {"trainset.csv": "...", "devset.csv": "...", "testset_w_refs.csv": "..."},
    "split_salt": "cepr-e2e-v1.1-20261230",
    "split_file_sha256": {"train": "...", "val_select": "...", "val_eval": "...", "test": "..."},
    "n_train_pairs": 0, "n_train_mrs": 0, "eval_split": "val_eval", "n_eval_mrs": 347,
    "data_condition": "raw", "leakage_report_sha256": "...",
    "tokenizer_sha256": "...", "vocab_size": 4096, "s_max": 64, "t_max": 48
  },
  "model": {"family": "cepr", "config_id": "cepr_min_k2_a2i", "config": {"...": null},
            "params_total": 0, "params_non_embedding": 0, "param_ref": 7679292,
            "param_delta_pct": 0.0, "matched": true},
  "seed": 1,
  "optimizer": {"name": "AdamW", "betas": [0.9, 0.98], "eps": 1e-8, "weight_decay": 0.01},
  "lr": {"peak": 8e-4, "grid": [4e-4, 8e-4, 1.6e-3], "schedule": "linear_warmup_linear_decay",
         "warmup_steps": 293, "warmup_frac": 0.1},
  "batch": {"tokens_per_batch": 2048, "grad_accum": 1},
  "budget": {"token_budget": 6000000, "token_unit": "non_pad_src_plus_tgt",
             "planned_rate_tok_s": 700, "est_hours_prelaunch": 2.38, "wallclock_cap": null},
  "selection": {"rule": "max val_select sacreBLEU", "decoder": {"I": 4, "length_beam": 1, "policy": "jsd"},
                "n_checkpoints_considered": 11, "selected_step": 0},
  "training": {"steps": 0, "tokens_seen": 0, "epochs": 0.0, "duration_sec": 0.0,
               "tokens_per_sec": 0.0, "peak_rss_mb": 0.0, "final_train_loss": 0.0,
               "diverged": false, "loss_spikes_per_1k": 0.0, "checkpoint_sha256": "...",
               "branch_jsd_curve": [{"step": 0, "pairwise_jsd": [[0.0]], "mean_gen_jsd": 0.0,
                                     "branch_acc": [0.0], "gate_usage_entropy": 0.0}]},
  "decoding": {"algorithm": "cepr_refine", "policy": "jsd", "I": 4, "adaptive": null,
               "stop": "fixed", "length_beam": 1, "beam": 1,
               "mean_passes": 0.0, "decoder_block_evals_A": 0.0, "gflops_per_sentence": 0.0,
               "edit_dynamics": {"remasked_changed_frac": 0.0, "wrong_to_right_frac": 0.0,
                                 "right_to_wrong_frac": 0.0, "net_correction": 0.0}},
  "metrics": {
    "bleu": 0.0, "bleu_signature": "nrefs:var|case:mixed|eff:no|tok:13a|smooth:exp|version:2.x",
    "chrf_pp": 0.0, "rougeL": 0.0,
    "sim_ref": 0.0, "sim_src": 0.0, "copy_rate": 0.0, "values_only_rate": 0.0,
    "ser": 0.0, "ser_missing": 0.0, "ser_wrong": 0.0, "ser_added": 0.0, "slot_recall": 0.0,
    "ppl_distilgpt2": 0.0, "ppl_ref": 0.0, "ppl_ratio": 0.0, "n_empty": 0,
    "rep_consec_word": 0.0, "rep_consec_bpe": 0.0, "rep_sent_frac": 0.0,
    "distinct_1": 0.0, "distinct_2": 0.0, "mean_len_ratio": 0.0,
    "bertscore_f1_rescaled": null, "lt_errors_per_100w": null,
    "bootstrap_ci95": {"bleu": [0.0, 0.0], "ser": [0.0, 0.0]}
  },
  "validation_study": {"state": "pass0|pass1|pass2", "draft": "length_correct|own_length",
                       "label": "strict|lenient", "base_error_rate": 0.0,
                       "auroc": {"jsd": 0.0, "argmax_dis": 0.0, "entropy": 0.0, "margin": 0.0,
                                 "conf": 0.0, "flip": 0.0, "combo": 0.0, "aleatoric": 0.0},
                       "auprc": {"...": 0.0}, "spearman": {"jsd_conf": 0.0, "...": 0.0},
                       "retention_curve_auc": {"jsd": 0.0, "conf": 0.0, "...": 0.0},
                       "uncertainty_decomp": {"total": 0.0, "aleatoric": 0.0, "epistemic": 0.0,
                                              "epistemic_share": 0.0},
                       "auroc_jsd_within_conf_deciles": 0.0, "mean_jsd": 0.0, "branch_cka": [[1.0]]},
  "efficiency": {"threads": 4, "interop_threads": 1, "affinity": "P-cores", "repeats": 5,
                 "latency_bs1_ms": {"median": 0.0, "iqr": [0.0, 0.0]},
                 "bs32_sentences_per_sec": 0.0, "bs32_tokens_per_sec": 0.0,
                 "per_system_best_threads": {"threads": 0, "latency_bs1_ms_median": 0.0},
                 "peak_rss_mb": 0.0, "peak_rss_over_baseline_mb": 0.0, "bg_cpu_load_pct": 0.0},
  "hardware": {"cpu": "13th Gen Intel(R) Core(TM) i7-1360P", "logical_cores": 16, "ram_gb": 15.69,
               "os": "Windows (10.0.26300)", "python": "3.11.9", "torch": "2.11.0+cpu",
               "packages": {"sacrebleu": "...", "tokenizers": "0.19.1", "transformers": "4.40.2",
                            "sentence_transformers": "5.1.0"}}
}
```

Validation of required fields and types runs at write time, and invalid files go to `experiments/results/invalid/`. **All tables, plots, Pareto fronts and statistical tests are generated by `experiments/scripts/make_report.py` from these JSON files and the `_outputs` jsonl files.** No number is hand-copied. Every report lists its exp_ids and the git commit (and dirty flag) it was built from.

---

## 14. Run order

1. Stage 3/4: implementation; KV-cache equivalence test; param_budget check against §9; re-measure throughput and freeze T* (§6.1, §6.3); decide LanguageTool/e2e-metrics; validate the SER matcher.
2. Stage 5: R00 → R01 gate → R02–R04 → R05–R08 → (R13, R15 per priority).
3. Stage 6: R09, R10.
4. Stage 7: R17 (if within budget).
5. Stage 8: R11, R12, R14, R16.
6. Stage 9: freeze and commit configs, then a single test evaluation of the final models (B1–B4, R11, R12 at 3 seeds; others at 1 seed, labelled).

## 15. Points requiring agreement with architecture v0.2 (flagged, not silently assumed)

1. V ≈ 4096 (V_real recorded), **S_max = 64, T_max = 48**, giving the reference ≈ 7,679,292 params (estimate). The exact number is set by ARCH v0.2.
2. B4 must train with per-branch auxiliary CE (λ_br > 0) so that p_k exists and is calibrated for the JSD/argmax signals.
3. The K=3 layout (if K·L_b = 4 is kept, H becomes K ∈ {1, 2, 4}).
4. A2(i) is the single cross-encoder mechanism for ablation A/B (D1 "one mechanism first").
5. The adaptive-θ re-masking variant (F) and the post-hoc stop-head training (G) need ARCH v0.2 to allow (a) a variable re-mask count and (b) training the stop head on a frozen model. Both are consistent with ARCH §6, which uses a stop-gradient input.

## 16. Deviation log

| Date | Section | Change | Reason |
|---|---|---|---|
| | | | |

## 17. Verification status

| Fact | Status |
|---|---|
| E2E license CC BY-SA 4.0 | **Verified**: authors' GitHub README at commit ab0d967 (2026-12-30); HF card agrees |
| E2E split counts 4,862/42,061; 547/4,672; 630/4,693 | **Verified from secondary sources**: Dušek et al. 2020 Table 3 (via search), HF card row counts. Re-counted in Stage 4 |
| Test MRs disjoint from train/dev | Stated in arXiv 1810.01170. **Re-checked in R00** |
| E2E lengths, BPE token counts, tokens/pair | **Estimates** from 2,190 train / 1,780 dev+test sampled rows and a BPE trained on 1,500 sample pairs (it reached only 1,541 types, so the full-data BPE will compress more) |
| CommonGen MIT (repo LICENSE, HF card), splits 67,389/4,018/1,497 | **Verified** (GitHub API, datasets-server) |
| `tatoeba_mt` gated; Tatoeba-Challenge training data CC BY-NC-SA 4.0 | **Verified** (HF API `gated: auto`; Tatoeba-Challenge README) |
| `tuetschek/e2e-cleaning` has no license | **Verified** (GitHub API `license: null`, README has no license section) |
| DART MIT tag; WebNLG GEM tag CC BY-NC 4.0; ViGGO tag CC BY-SA 4.0 | HF tags **verified**. The provenance conflict for DART is our inference |
| Diffusion-LM uses E2E | **From memory**; literature agent to confirm |
| Throughput scaling (∝ 1/N_eff) and all hours | **Assumption/estimate**; re-measured in Stage 4 |
| Evaluation-time estimates | **Estimates** |
