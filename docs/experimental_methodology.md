# Experimental Methodology

Status: **pre-registered v1.0** (written 2026-12-30, before any model training).
Owner: Experimental Scientist.
Scope: CPU-only training and evaluation of small (5–15M parameter) text-to-text non-autoregressive (NAR) models against autoregressive (AR) and Mask-Predict baselines.

Changes to this document after the first tournament run must be appended to the **Deviation log** (Section 13) with date and reason. Do not edit sections silently.

---

## 0. Hardware and software envelope

| Item | Value |
|---|---|
| CPU | Intel i7-1360P (4 P-cores + 8 E-cores, 16 threads, AVX2, no native bf16) |
| RAM | 15.7 GB total, about 2.5 GB free at planning time (`experiments/reports/environment.json`) |
| Python / torch | 3.11.9 / 2.11.0+cpu (MKL, oneDNN, OpenMP available) |
| Installed | datasets 2.19.1, transformers 4.40.2, tokenizers 0.19.1, sentence-transformers 5.1.0, rouge_score, nltk 3.9.2, numpy 1.26.4, scipy 1.13.0, pandas 2.2.2, psutil 6.1.1, sentencepiece 0.2.0, OpenJDK 22 |
| **To install** | `sacrebleu` (BLEU, chrF), `bert_score` (BERTScore), `sacremoses` (detokenising WikiAuto). Optional: `language_tool_python` (grammar check). `evaluate` is **not** required: SARI gets its own implementation (Section 5.6) |

Because the machine has hybrid P/E cores and little free RAM, every throughput number in this document is an **estimate**. Phase 0 (Section 3.5) replaces the estimates with measurements from `experiments/scripts/cpu_benchmark.py`.

---

## 1. Task and dataset selection

### 1.1 Decision

| Role | Task | Dataset (HF id / config) | Why |
|---|---|---|---|
| **Primary** (iteration loop and decoder tournament) | Paraphrase generation | `nyu-mll/glue` / `qqp`, duplicate pairs only (`label == 1`) | Very short sequences (about 11 words a side), about 149k pairs, and an established paraphrase-generation benchmark for NAR and diffusion text models (e.g. DiffuSeq uses QQP). Cheapest real task on CPU. |
| **Secondary A** (generalisation: longer inputs, editing-style task) | Sentence simplification | `GEM/wiki_auto_asset_turk` / `wiki_auto_asset_turk` (train/val) + `facebook/asset` / `simplification` (val/test, 10 refs) | Standard WikiAuto→ASSET protocol, multi-reference test, established metric (SARI). Lengths are moderate (about 27→22 words). |
| **Secondary B** (generalisation: high-entropy, constrained generation) | Concept-to-sentence | `allenai/common_gen` / `default` (references grouped from `GEM/common_gen`) | Very short targets (about 8 words). Tests whether parallel decoding can satisfy lexical constraints. MIT license. |
| **Debug only** | Synthetic copy / reverse / sort | generated in code (no download) | Exact-match sanity checks for every decoder; trains in minutes. |

### 1.2 Candidates considered and rejected

| Candidate | Verified facts | Decision and reason |
|---|---|---|
| Denoising / reconstruction from WikiText-103 (`Salesforce/wikitext`, `wikitext-103-raw-v1`) | Exists. train 1,801,350 / val 3,760 / test 4,358 *lines* (paragraph lines, not sentences; sampled non-empty lines average about 78 words). License CC-BY-SA-3.0 / GFDL. | **Not used as a benchmark.** It is a derived task with no established metric or published numbers, and its difficulty depends entirely on the noise function we choose. Kept as an *optional* extra task (Section 1.6) if a third generalisation check is needed. |
| PAWS (`google-research-datasets/paws`, `labeled_final`) | train 49,401 / val 8,000 / test 8,000; about 43% positive in the rows we sampled, so about 21k positive train pairs. Sentences about 21 words. License: "may be freely used for any purpose" (dataset card). | Rejected as a generation benchmark. Positive pairs are word-swap and back-translation variants with very high lexical overlap, so the copy-the-input baseline is close to the ceiling. Could serve as a stress test later. |
| MRPC (`nyu-mll/glue`, `mrpc`) | train 3,668 / val 408 / test 1,725 | Too small (about 2.5k positive train pairs). |
| ChatGPT paraphrases (`humarin/chatgpt-paraphrases`) | Exists; license tag `openrail` | Rejected. The targets are synthetic LLM output (another model's distribution), the license is unusual for a dataset, and there is no established benchmark protocol. |
| ParaNMT-50M subsets | **Not verified on HF** | Rejected. Noisy back-translated data with no canonical HF split. |
| Gigaword headline generation | `Harvard/gigaword` and `gigaword` return "does not exist or not accessible without authentication" from the HF API (checked 2026-12-30). Underlying data is LDC-derived. | Rejected. Not reachable in canonical form, and the licensing is unclear. |
| XSum | Not queried | Rejected without verification. Documents average several hundred words, far beyond the CPU sequence budget. |
| TurkCorpus / WikiLarge | TurkCorpus is included as `test_turk` (359) inside the GEM config. WikiLarge exists only as community re-uploads (e.g. `eilamc14/wikilarge-clean`, `WilliamAboucaya/wikilarge`) with no canonical id. | We use WikiAuto for training and ASSET for testing (the current standard). TurkCorpus (8 refs) is reported as a secondary test set. WikiLarge is not used. |

### 1.3 Dataset table (verified values)

All split sizes come from `https://datasets-server.huggingface.co/info` on 2026-12-30. Word lengths come from 100–300 rows sampled through `/rows` at offsets 0, 5000 and 20000: they are estimates, not full-corpus statistics. BPE token counts assume about 1.3 BPE tokens per word for an 8k byte-level BPE (**estimate, to be measured in Phase 0**). Repo revisions are the HF `sha` on that date. Pin them in the loader (`revision=`).

| Field | QQP (primary) | WikiAuto + ASSET (secondary A) | CommonGen (secondary B) |
|---|---|---|---|
| HF id | `nyu-mll/glue` | `GEM/wiki_auto_asset_turk` (+ `facebook/asset`) | `allenai/common_gen` (+ `GEM/common_gen` for grouped refs) |
| Config | `qqp` | `wiki_auto_asset_turk` (+ `simplification`) | `default` |
| Revision (sha) | `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c` | `ac2b97468b38cb35fcebe327ac8e1cb6b55b6b99` (+ asset `c7f2fa4bae55ae656091805d4416c1374582bb4e`) | `792db818e8199aff8f77e183caf7d03de451b426` (+ GEM `586b0f50565225fbc748b0001a992d1672d62440`) |
| Format | parquet (no loading script) | parquet | parquet |
| License | HF tag `other`. Quora's original release points to the Quora Terms of Service; secondary sources read this as **non-commercial**. **Exact terms not verified** from Quora's own page. Research use only, and we do not redistribute the data. | GEM card: WikiAuto CC BY-NC 3.0, ASSET CC BY-NC 4.0, TurkCorpus GPL-3.0. **Conflict:** `facebook/asset` is tagged CC-BY-SA-4.0. Research use only, no redistribution. | MIT (HF tag on both `allenai/common_gen` and `GEM/common_gen`) |
| Official splits | train 363,846 / val 40,430 / test 390,965 (all pairs; **test labels hidden**) | train 483,801 / val 20,000 / test_asset 359 / test_turk 359 (+ test_wiki 720, test_contract 659, challenge sets). ASSET: val 2,000 / test 359, 10 refs each | train 67,389 / val 4,018 rows (= 993 concept sets in GEM, 4 refs on average) / test 1,497 (**targets hidden**) |
| Usable pairs | About 37–39% positive → about 134k (train) + about 15k (val) ≈ **149k**. This matches the 149,263 pairs in `sentence-transformers/quora-duplicates` `pair`. | 483,801 train pairs | 67,389 train rows (about 32k concept sets, **estimate**) |
| Avg length (words) | q1 11.4 (median 10, p95 24); q2 11.3 (p95 25) | train source 26.7 (p95 50), target 22.0 (p95 44); ASSET test source 19.1 (max 38), refs 15.3 | concepts 3–5 per set; target 8.4 (p95 15) |
| Avg length (BPE, est.) | about 15 + 15 | about 35 + 29 | about 8 + 12 |
| **Subset used** | Tournament: **50k** train pairs. Final runs: **all filtered train** (about 135k) under a fixed token budget. Val: 5k (tournament uses a fixed 2k `val_small`). Test: 5k. | Train: **40k** random pairs from WikiAuto train after filtering. Selection: ASSET val (2,000). Test: ASSET test (359), TurkCorpus test (359) as a secondary report. | Train: all rows minus the held-out dev concept sets. Dev: **1,000 concept sets** carved from train. Test: official **validation** (993 sets, multi-ref). |
| Max length filter | src ≤ 40 and tgt ≤ 40 BPE tokens (expected to drop under 3%, to be measured) | train: src ≤ 64, tgt ≤ 48 BPE tokens, and length ratio tgt/src in [0.2, 1.5]. Test is **not** filtered. | tgt ≤ 32 BPE tokens. Test is not filtered. |
| Download footprint | about 74 MB parquet (whole QQP config). Only train and validation parquet files are needed. | about 94 MB for the GEM config. ASSET about 1 MB. | about 3.4 MB |

### 1.4 Preprocessing (deterministic, implemented once in `src/data/`, versioned)

Common to all tasks:

1. Unicode NFKC normalisation, strip, collapse internal whitespace. Keep case and punctuation (BLEU is case-sensitive).
2. Drop rows with an empty source or target.
3. Drop exact duplicate (source, target) pairs within each split.
4. Length filter as in the table, applied after BPE training. Report the number of rows dropped.

Task-specific:

- **QQP.** Keep `label == 1` rows from the official `train` and `validation` splits (the official test has `label = -1`). Direction is question1 → question2 (one direction only, no symmetric augmentation). Drop pairs where normalised q1 == q2 (case-insensitive).
- **WikiAuto.** GEM train and val text is **pre-tokenised** (e.g. `friendship , passionate`), while ASSET and TurkCorpus are raw text. Apply `sacremoses.MosesDetokenizer(lang="en")` to WikiAuto source and target, so training and test text share one surface form. Verify on 50 samples that the round-trip is sensible. Drop pairs with source == target (about 0 expected). The ASSET source sentences are identical to the TurkCorpus source sentences, so both test sets share one decode.
- **CommonGen.** Input string = concepts joined with `" "` after sorting alphabetically (removes order artefacts). Output = target sentence. Training uses every (concept set, target) row. Evaluation groups references by concept set (`GEM/common_gen` `references` field), giving one prediction per concept set.

### 1.5 Deterministic split procedure and leakage checks

Global data seed: `DATA_SEED = 20261230`. Split assignment never depends on Python `hash()` (randomised per process). It uses `int(hashlib.sha256(f"{DATA_SEED}:{key}".encode()).hexdigest()[:8], 16) / 2**32`.

**QQP (group-aware split; required, because the same question appears in many pairs):**
1. Build an undirected graph over normalised (lowercased, whitespace-collapsed) question strings. Each positive pair is an edge.
2. Compute connected components (union-find). Each component's key is its lexicographically smallest member string.
3. Pool official train and val positives, then assign whole components by hash value: test if `h < p_test`, val if `p_test ≤ h < p_test + p_val`, otherwise train. Choose `p_*` so that test and val each come to about 5,000 pairs (iterate in component-key order and stop when the target is reached).
4. `val_small` = the first 2,000 val pairs in hash order. This is the fixed tournament selection set.
5. `train_50k` = the first 50,000 train pairs in hash order. Larger subsets are supersets (nested), so learning curves are comparable.

**WikiAuto / ASSET:**
- Remove from WikiAuto train and val any pair whose normalised source string, or whose source with character 5-gram Jaccard ≥ 0.8, matches an ASSET/TurkCorpus val or test source (all are from English Wikipedia). Report the count.
- `train_40k` = the first 40,000 filtered train pairs in hash order of the source string.

**CommonGen:**
- Dev = the 1,000 train concept sets with the smallest hash of the sorted concept string. All rows for those sets go to dev.
- Remove from train and dev any concept set that is identical (as a sorted set) to a test concept set. Report the count (the CommonGen design intends zero overlap).

**Leakage report (generated automatically and stored in `experiments/reports/leakage_<task>.json`):**
- Exact overlap of normalised source strings, target strings, and (source, target) pairs between every pair of splits. Must be 0 for QQP by construction. For the other tasks, report the count and remove the overlaps.
- Near-duplicate count: MinHash (character 5-grams, 128 perms, Jaccard ≥ 0.9) between train and test sources. Report the count. Remove from train if over 0.5% of test.
- SHA256 of each processed split file, stored with the dataset version string (Section 9).

### 1.6 Optional denoising task (only if a third check is needed)

Source: WikiText-103 raw. Split lines into sentences with `nltk.sent_tokenize`. Keep sentences of 8–30 words with no `@` markup or headings. Take train sentences from the train split and test sentences from the test split. Corruption is deterministic per sentence (seeded by sha256 of the sentence plus seed): token masking 15%, deletion 10%, local shuffle within a window of 3. Target = the clean sentence. Not part of the pre-registered evaluation.

### 1.7 Synthetic debug task

Generated by `src/data/synthetic.py` with seed 0. Vocabulary is 64 symbols. Lengths are uniform in [4, 24]. Tasks are `copy`, `reverse` and `sort` (ascending by symbol id). 20k train / 1k val / 1k test, regenerated identically every time. Every decoder must reach **≥ 99% exact match on `copy` and ≥ 95% on `reverse`** before being trained on real data. `sort` is reported for information only. The synthetic task is never used for model selection or in any reported table except the debug appendix.

---

## 2. Tokenisation

- **One shared BPE per task** (source and target share a vocabulary and tied embeddings), trained **only on the training split** of that task, on the raw human text (never on distilled data or val/test).
- Library: `tokenizers` 0.19.1, `ByteLevelBPETokenizer` (lossless decode, so metrics run on exact detokenised strings). Settings: `vocab_size=8000`, `min_frequency=2`, `add_prefix_space=True`.
- Special tokens (fixed ids 0–5): `<pad>`, `<s>`, `</s>`, `<unk>`, `<mask>`, `<sep>`.
- Training input is iterated in hash order (deterministic). Save `tokenizer.json` to `data/processed/<task>/tokenizer.json`. Record its SHA256 in every results JSON.
- The synthetic task uses a trivial symbol-level vocabulary.
- All metrics are computed on **detokenised strings** (`tokenizer.decode(ids, skip_special_tokens=True).strip()`), never on BPE pieces. The only exception is the BPE-level repetition rate, which is reported separately.

---

## 3. Training budgets and CPU time estimates

### 3.1 Assumptions

- The model is about 10M parameters: d=256, 4 heads, FFN 1024, 4 encoder and 4 decoder layers, tied 8k embeddings. That is about 7.4M in transformer layers plus 2.0M in embeddings, about 9.4M total.
- Throughput of **1.5k / 2k / 3k padded tokens per second** (source + target tokens through forward + backward + AdamW), conservative / middle / optimistic.
- 1.15× padding overhead with length-bucketed batching.

### 3.2 Per-epoch estimates

| Task / subset | Pairs | Tokens per pair (src+tgt, padded) | Tokens per epoch | Epoch @1.5k | @2k | @3k |
|---|---|---|---|---|---|---|
| QQP `train_50k` | 50,000 | about 34 | 1.7M | 19 min | 14 min | 9 min |
| QQP full filtered | about 135,000 | about 34 | 4.6M | 51 min | 38 min | 26 min |
| WikiAuto `train_40k` | 40,000 | about 70 | 2.8M | 31 min | 23 min | 16 min |
| CommonGen full train | about 63,000 | about 22 | 1.4M | 15 min | 12 min | 8 min |
| Synthetic | 20,000 | about 30 | 0.6M | 7 min | 5 min | 3 min |

### 3.3 Run budget rule (pre-registered)

Every run gets a fixed **training token budget** and a **wall-clock cap of 100 minutes**, whichever comes first. Both are recorded.

| Task | Token budget per run | Expected wall time @2k tok/s | Equivalent epochs |
|---|---|---|---|
| QQP tournament (`train_50k`) | 8.5M | about 71 min | about 5 |
| QQP final (full) | 11M | about 92 min | about 2.4 |
| WikiAuto (`train_40k`) | 8.4M | about 70 min | about 3 |
| CommonGen | 7M | about 58 min | about 5 |
| Synthetic | 1.5M | about 12 min | about 2.5 |

Decoders with extra training passes (e.g. glancing sampling or refinement losses that need two decoder passes) consume the **same token budget**. Their extra cost shows up as more wall time and is reported, not hidden. If a variant would exceed the wall-clock cap, the cap applies and the run is flagged `budget_truncated: true`.

### 3.4 Total compute (primary)

8 models × 2 data conditions (raw / KD; the AR baseline is raw only, plus an optional KD run) × 3 seeds ≈ 45 runs × about 75 min ≈ **56 CPU-hours**. Secondary tasks: 8 models × the condition chosen on primary × 3 seeds ≈ 24 runs per task × about 65 min ≈ **26 CPU-hours per task**. Plus AR teachers and distillation (about 3 h per task). Overnight scheduling is assumed. Only one training run executes at a time. Latency benchmarks never run concurrently with training.

### 3.5 Phase 0 calibration (mandatory before any tournament run)

1. Run `python -m experiments.scripts.cpu_benchmark --out experiments/reports/cpu_benchmark.json`.
2. Freeze `torch.set_num_threads(T*)` (the measured best T, expected 8–12), `torch.set_num_interop_threads(1)`, and `OMP_NUM_THREADS=T*` for **all** training and evaluation, and record them.
3. Measure the actual tokens per second on the real QQP batches.
4. If throughput is below 1.5k tok/s, shrink the token budgets proportionally (not the model). Record the change in the deviation log.
5. Check peak RSS during training stays under 1.5 GB (headroom for the 2.5 GB free). If not, reduce the batch size in tokens and keep the effective batch through gradient accumulation.

Default optimisation (all models, unless a model's method requires otherwise, which must be logged): AdamW (β = 0.9, 0.98, eps 1e-8, weight decay 0.01), peak lr 5e-4, inverse-sqrt schedule with 1,000 warmup steps, batch ≈ 4,096 tokens (accumulation allowed), dropout 0.1, label smoothing 0.1, grad-clip 1.0, fp32. Checkpoint every 1,000 steps. The best checkpoint is chosen by **val loss** for AR models and by **`val_small` BLEU** (decoded every 2,000 steps) for NAR models. Selection never looks at test.

---

## 4. Knowledge distillation (KD)

NAR translation results in the literature depend on **sequence-level knowledge distillation** (Kim & Rush, 2016; Gu et al., 2018; Zhou et al., 2020): the NAR student is trained on the outputs of an AR teacher, which reduces target multimodality. Without KD, NAR quality usually drops substantially. Results without KD are therefore not comparable to published NAT numbers, and results with KD partly measure the teacher.

Protocol:
- **Teacher.** A separate AR Transformer per task, trained on raw train data. Size is up to 15M params (d=320, 6+6 layers allowed) and is reported. Its checkpoint, config and SHA256 are logged. The teacher is **never** one of the 8 compared baselines, even though it has the same architecture family. It is selected on val loss and then frozen.
- **Distilled data.** Decode **only the training sources** of the subset in use with beam size 4, length penalty 1.0, and max length = src_len × 1.5 + 10. Replace the targets. Val and test references are **always the original human references**. Store the result as `data/distilled/<task>/<teacher_sha8>/train.jsonl` with the teacher hash in the dataset version string.
- **Distillation cost estimate.** 50k sentences at about 40–80 sentences/s (batched beam 4, about 10M model, short inputs; **estimate**) ≈ 10–20 min for QQP and about 20–40 min for WikiAuto.
- **Conditions.** Every NAR model (vanilla NAT, Mask-Predict, and our variants) is trained under **both** `data_condition = raw` and `data_condition = kd`. The AR baseline is trained on raw (main) and optionally on KD. The teacher's own test scores are reported as a reference row.
- **Teacher-copy check.** Report BLEU of each student's outputs against the teacher's outputs on the test sources. A student that only imitates the teacher scores high here. This is reported, not scored.
- The tournament runs on the KD condition. The raw-condition results answer the separate question of how much each decoder depends on KD.

---

## 5. Metrics: exact implementations

All metrics are implemented in `src/eval/metrics.py`. Each one has a unit test with fixed inputs and expected outputs. Hypotheses and references are detokenised strings. Multi-reference sets are lists of lists. Every metric is reported ×100 where it naturally ranges over [0, 1], unless stated otherwise.

### 5.1 sacreBLEU (install `sacrebleu`)

```python
from sacrebleu.metrics import BLEU, CHRF
bleu = BLEU()                       # defaults: tokenize='13a', smooth_method='exp', lowercase=False
refs_T = list(map(list, zip(*refs_padded)))  # transpose: one list per reference index
score = bleu.corpus_score(hyps, refs_T).score
sig = str(bleu.get_signature())     # stored in results JSON
chrf = CHRF(word_order=2).corpus_score(hyps, refs_T).score   # chrF++, secondary
```
Multi-reference sets with unequal reference counts (CommonGen) are padded with `None`, which sacrebleu supports for missing references.

**iBLEU** (QQP only): `iBLEU = 0.8 * BLEU(hyp, refs) − 0.2 * BLEU(hyp, [src])` (Sun & Zhou, 2012, α = 0.8). It penalises copying the input.

### 5.2 ROUGE-1/2/L (`rouge_score`)

```python
from rouge_score import rouge_scorer
sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
# per sentence: max F-measure over references, then the corpus mean x100
```

### 5.3 BERTScore (install `bert_score`)

```python
from bert_score import score
P, R, F = score(hyps, refs_list, model_type="distilbert-base-uncased", num_layers=5,
                lang="en", rescale_with_baseline=True, idf=False,
                batch_size=64, device="cpu")
```
- `distilbert-base-uncased` (66M) was chosen for CPU cost and RAM. Layer 5 is bert_score's default for this model.
- A rescale baseline file `rescale_baseline/en/distilbert-base-uncased.tsv` **exists in the bert_score repo** (verified via the GitHub API on 2026-12-30).
- Report **rescaled F1** (primary) and raw F1, and store the hash code string (`bert_score.utils.get_hash`). Multi-reference input takes the max over references (bert_score's built-in behaviour for lists of lists).
- Optional on the final test only: `roberta-base` (layer 10, baseline file also exists) as a robustness check.

### 5.4 Sentence-embedding cosine (semantic preservation)

```python
from sentence_transformers import SentenceTransformer
st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
e = lambda xs: st.encode(xs, batch_size=128, normalize_embeddings=True, convert_to_numpy=True)
sim_ref = max over refs of (e(hyp) · e(ref))   # per sentence
sim_src = e(hyp) · e(src)
```
Report the corpus means of `sim_ref` and `sim_src`. On CommonGen, `sim_src` against a bag of concepts is only weakly meaningful, so it is reported but not scored.

### 5.5 Exact match

- `EM_strict`: hyp == any ref after `.strip()`.
- `EM_norm`: equal after lowercasing, removing punctuation (`string.punctuation`) and collapsing whitespace.
- `copy_rate`: the share of outputs where `EM_norm(hyp, src)` holds. This is a degenerate-copy diagnostic for QQP and WikiAuto.
- On the synthetic task, EM_strict is the main metric.

### 5.6 SARI (simplification; self-contained implementation)

`src/eval/sari.py` ports the sentence-level SARI of Xu et al. (2016), as distributed in `evaluate`'s `sari` metric (itself from tensor2tensor). The steps are: sacrebleu 13a tokenisation, lowercase, n-grams for n = 1..4, add/keep F1 and deletion precision, averaged over n, then `SARI = (F_add + F_keep + P_del) / 3`, averaged over sentences, ×100.
- **Unit test:** source `"About 95 species are currently accepted."`, prediction `"About 95 you now get in."`, references `["About 95 species are currently known.", "About 95 species are now accepted.", "95 species are now accepted."]`. Expected SARI ≈ **26.95** (the value in the `evaluate` documentation, recalled rather than re-run; re-check once against `pip download evaluate` source if there is any doubt).
- Caveat: EASSE's `corpus_sari` (the most common number in simplification papers) aggregates differently and can differ by about 1 point. Our numbers are internally consistent but not directly comparable to EASSE tables. The deviation is documented.
- Also report the **identity baseline** (output = source) and the **reference-as-system** SARI (leave-one-reference-out) for calibration.

### 5.7 Constraint coverage (CommonGen)

Coverage = mean over test sets of |concepts matched| / |concepts|. A concept matches if it equals the lemma of some output token. Lemmas come from `nltk.stem.WordNetLemmatizer` (try POS v, n, a, and accept any match) on lowercased `nltk.word_tokenize` output (needs the small `wordnet` and `punkt` corpora, about 30 MB). Deviation: the official CommonGen evaluation uses spaCy lemmas, and CIDEr/SPICE are **not** computed (Java SPICE is heavy). We report BLEU-4, ROUGE-L, BERTScore and coverage only.

### 5.8 Repetition and diversity

- `rep_consec_word`: Σ_i [w_i == w_{i−1}] / Σ (len − 1) over whitespace-split lowercased words, corpus-level.
- `rep_consec_bpe`: the same over BPE ids. This is the classic NAT token-repetition symptom.
- `rep_sent_frac`: share of outputs with ≥ 1 consecutive repeated word.
- `distinct_1`, `distinct_2`: unique n-grams / total n-grams over all outputs (corpus-level, lowercased words).
- `mean_len_ratio`: mean(len(hyp) / len(best-matching ref)) in words. Also flags truncation or over-generation.

### 5.9 Fluency proxy: perplexity under distilgpt2

```python
tok = AutoTokenizer.from_pretrained("distilgpt2"); lm = AutoModelForCausalLM.from_pretrained("distilgpt2").eval()
ids = [tok.bos_token_id] + tok(hyp)["input_ids"]          # score each sentence independently
nll = cross-entropy of ids[1:] given ids[:-1], summed     # no padding inside a sentence; batch with masks
corpus_ppl = exp(Σ nll / Σ n_tokens); also median per-sentence PPL
```
Also compute it for the references (`ppl_ref`) and report `ppl_ratio = corpus_ppl / ppl_ref`. Empty outputs get PPL = +inf, are counted and reported, and are excluded from the mean. PPL rewards short, bland text, so it is never interpreted without the quality metrics.

### 5.10 Optional grammar check

If `language_tool_python` is installed and its LanguageTool server starts (OpenJDK 22 is present; the first run downloads about 200 MB), report `lt_errors_per_100w`: matches in the `GRAMMAR`, `PUNCTUATION` and `CONFUSED_WORDS` categories per 100 words, excluding `TYPOS` and `CASING` (proper nouns). **Whether it is available is decided and frozen in Phase 0** (see criterion C3).

### 5.11 Efficiency (measured in `src/eval/benchmark.py`, one fresh subprocess per model)

- Threads: `torch.set_num_threads(T*)` and `set_num_interop_threads(1)` from Phase 0. Recorded.
- `torch.inference_mode()`, model in `eval()`, fp32, no `torch.compile` (unless all models use it equally; then it is logged).
- **End-to-end** = raw input strings → tokenise → encode → decode loop (all iterations and length candidates) → detokenise → output strings.
- Warm-up: 20 batches, discarded.
- **Batch size 1 latency:** the first 500 sentences of the selection or test set in fixed (unsorted) order. Report median, p90 and mean ms per sentence.
- **Batch size 32 throughput:** the whole set in fixed order, batches of 32 consecutive inputs (not length-sorted). Report sentences/s and output tokens/s (BPE tokens, excluding special tokens).
- Each measurement is repeated 3 times; report the median of the repeats. The laptop is on AC power with the same Windows power plan, and no training runs concurrently.
- **Peak RAM:** `psutil.Process().memory_info().peak_wset` (Windows peak working set) read at the end of the benchmark subprocess, minus the baseline after imports. Report both. Training peak RAM is recorded the same way in the training process.
- **Parameters:** `sum(p.numel() for p in model.parameters())`, counting tied weights once, including the length predictor. Also non-embedding params.
- **Iterations:** `seq_steps` = number of sequential decoder invocations per sentence (AR: generated length, mean over the set; vanilla NAT: 1; Mask-Predict: T). Parallel length candidates count once. `decoder_passes` = seq_steps × length candidates × beam.
- Decoding settings are pre-registered: AR uses beam 4 (main) and greedy (reported). Mask-Predict uses T = 10 and length beam 3. Vanilla NAT uses argmax with length beam 1. Our variants use whatever their config states, which is frozen before the tournament.

---

## 6. Pre-registered scoring methodology: decoder tournament

**Data:** primary task (QQP), KD condition, `val_small` (2,000 pairs) for every quality metric. Efficiency metrics are measured on the same 2,000 inputs. **The test set is not touched during the tournament.**

**Candidates:** every decoder configuration entered before the tournament starts (the 8 baselines in Section 10, plus any listed variants). Screening uses 1 seed per candidate. The top 4 by weighted score, plus all 8 baselines, are re-run with seeds {1, 2, 3}. Final scores use seed means.

### 6.1 Criteria, metrics and weights

| # | Criterion | Exact metric (val_small, mean over seeds) | Direction | Weight |
|---|---|---|---|---|
| C1 | Quality | sacreBLEU (13a, case-sensitive) vs references | higher | 0.25 |
| C2 | Semantic preservation | 0.5·mean `sim_ref` + 0.5·mean `sim_src` (MiniLM-L6-v2 cosine) | higher | 0.15 |
| C3 | Grammaticality | distilgpt2 `ppl_ratio` (Section 5.9). If LT is frozen as available in Phase 0: the mean of the ranks of `ppl_ratio` and `lt_errors_per_100w` | lower | 0.10 |
| C4 | Consistency across seeds | std over 3 seeds of C1 BLEU (screening-only candidates are scored after the re-run, or excluded from C4 with an equal re-weighting noted) | lower | 0.05 |
| C5 | Parallel efficiency | bs = 32 end-to-end sentences/s | higher | 0.10 |
| C6 | Iteration count | `seq_steps` (mean sequential decoder invocations per sentence) | lower | 0.05 |
| C7 | CPU latency | bs = 1 end-to-end median ms per sentence | lower | 0.10 |
| C8 | Memory | inference peak working set at bs = 32 (MB, after-imports baseline subtracted) | lower | 0.05 |
| C9 | Parameters | total params (tied counted once) | lower | 0.05 |
| C10 | Training stability | `instability = n_diverged_seeds + mean(loss_spikes per 1k steps)`. A loss spike is a step where train loss > 1.5 × the median of the previous 200 steps. Diverged means NaN/inf, or a final val loss more than 10% above that run's best val loss | lower | 0.10 |
| | **Total** | | | **1.00** |

### 6.2 Normalisation and aggregation

- **Primary (rank-based):** for each criterion, rank the N candidates (best = 1, ties get the average rank). Normalise as `s = (N − rank) / (N − 1)` ∈ [0, 1]. Weighted score = Σ w_c · s_c.
- **Sensitivity 1 (min-max):** `s = (x − worst) / (best − worst)`, with log scale for C5, C7, C8, C9. The same weights apply.
- **Sensitivity 2 (weight robustness):** 1,000 draws of weights from Dirichlet(α = 10·w) (seed 0). Report how often each candidate ranks first and its mean rank.
- **Gates (applied before scoring, reported):** (a) at least 2 of 3 seeds do not diverge; (b) `copy_rate ≤ 0.5` on val_small; (c) the synthetic sanity thresholds (Section 1.7) are passed. Gated-out candidates are listed with the reason.
- **Declared winner** = highest rank-based score. If the top two differ by < 0.05 in score **and** their C1 paired-bootstrap 95% CI on val includes 0, both are declared co-winners, and the cheaper one (lower C7) is used as "best combined" input.

### 6.3 Pareto report (always produced; the trade-offs are the main result)

- Compute the non-dominated set over seed-mean (C1 BLEU ↑, C2 ↑, C7 latency ↓, C5 throughput ↑, C8 memory ↓, C9 params ↓).
- Plots: BLEU vs bs = 1 latency, BLEU vs bs = 32 throughput, and BLEU vs seq_steps, with ±1 std error bars over seeds and the front highlighted.
- Mark candidates that are "statistically on the front": those not on the front but whose BLEU 95% CI overlaps a front member at equal or better cost.
- The report states explicitly which candidate wins under each single criterion.

### 6.4 Selection and test discipline

- All selection (checkpoint, hyperparameters, decoder settings, tournament) uses validation data only (`val_small` for the tournament, full val for the final hyperparameter check).
- After the "best combined" configuration is frozen and committed (commit hash recorded), each of the 8 baselines × 3 seeds is evaluated **once** on test for each task. Any re-run on test after inspecting test results must be logged as a deviation and reported.

---

## 7. Statistics

- **Seeds.** 3 seeds {1, 2, 3} for every reported configuration where the budget allows (a minimum of 3 for the 8 baselines on the primary task). The seed controls initialisation, dropout and batch order. The data split is fixed by `DATA_SEED` and does not vary.
- **Aggregation.** Report mean ± sample std (ddof = 1) over seeds for every metric.
- **CIs over sentences.** Non-parametric bootstrap with B = 1,000 resamples of test-sentence indices (seed 12345), percentile 95% CI. Corpus-level metrics (BLEU, chrF, SARI corpus, distinct-n) are recomputed on each resample. Sentence-level metrics are averaged. With 3 seeds, the per-resample value is the mean over seeds of the metric computed on the same indices.
- **Paired comparisons.** Paired bootstrap resampling (Koehn, 2004) with identical indices for both systems and B = 1,000. Report Δ = A − B, its 95% CI, and one-sided p = share of resamples with Δ ≤ 0.
- **Multiple comparisons.** The pre-registered comparison family per task is: each "ours" variant vs vanilla NAT, vs Mask-Predict, and vs AR, plus raw vs KD for each NAR model. Holm–Bonferroni correction is applied within that family. All other comparisons are labelled exploratory.
- **Seed variance vs sentence variance.** Bootstrap CIs capture test-set sampling only. With 3 seeds, the std is a crude estimate (its own 95% CI spans roughly 0.5× to 6× the true std). A difference is only called robust if the paired-bootstrap CI excludes 0 **and** the seed-mean difference exceeds 2 × the larger seed std.
- **What CPU-scale results cannot establish:**
  - They say nothing about scaling. Rankings at 10M params, a few million training tokens and 2–5 epochs may reverse at 100M+ params or with full convergence. NAR methods especially are known to benefit disproportionately from scale and longer training.
  - They are not comparable to published NAT numbers (WMT translation, large-model QQP/WikiAuto results). Data, size and compute differ, and we do not claim state of the art.
  - Latency rankings are specific to this hybrid-core laptop CPU and to fp32 PyTorch eager mode. GPU parallelism, where NAR speed-ups are usually reported, is not measured. A NAR advantage at bs = 1 on CPU can shrink or grow at bs = 32 or on GPU.
  - Undertrained models: differences may reflect convergence speed rather than final capacity. Learning curves (val BLEU vs tokens) are reported to make this visible.
  - Automatic metrics only. No human evaluation, so the fluency and grammaticality proxies (GPT-2 PPL, LanguageTool) are imperfect.
  - KD results depend on one small teacher per task, so the size of the KD effect is not general.

---

## 8. Experiment ID and directory layout

- **Experiment ID:** `{YYYYMMDD}-{task}-{model}-{cond}-s{seed}-{gitsha7}`, e.g. `20270105-qqp-maskpredict-kd-s2-a1b2c3d`. The ID is generated by the training script, never typed by hand. If the working tree is dirty, the script refuses to start (or appends `-dirty` and sets `"git_dirty": true` when running in debug mode).
- `experiments/results/<exp_id>.json`: one file per run (schema below).
- `experiments/logs/<exp_id>.log` and `<exp_id>_train_curve.csv` (step, tokens, train_loss, lr, grad_norm, val_loss, val_bleu).
- `experiments/results/<exp_id>_outputs/{val_small,test}.jsonl`: per-sentence source, references, hypothesis and per-sentence metrics, kept for bootstrap and qualitative analysis.
- `checkpoints/<exp_id>/best.pt`, with its SHA256 in the JSON.

## 9. Results JSON schema (`schema_version: 1`)

```json
{
  "schema_version": 1,
  "exp_id": "20270105-qqp-maskpredict-kd-s2-a1b2c3d",
  "created_utc": "2027-01-05T03:12:44Z",
  "git": {"commit": "a1b2c3d...", "dirty": false},
  "task": "qqp",
  "model": "maskpredict",
  "baseline_slot": 3,
  "data_condition": "kd",
  "teacher": {"exp_id": "...", "checkpoint_sha256": "...", "beam": 4},
  "dataset": {
    "hf_id": "nyu-mll/glue", "config": "qqp", "revision": "bcdcba79...",
    "version": "qqp-v1-DATA_SEED20261230-train50k-kd_<teachersha8>",
    "train_subset": "train_50k", "eval_split": "val_small|test",
    "n_train": 50000, "n_eval": 2000,
    "split_file_sha256": {"train": "...", "val_small": "...", "test": "..."},
    "tokenizer_sha256": "...", "vocab_size": 8000
  },
  "seed": 2,
  "config": {"...full resolved model + training config...": null},
  "optimizer": {"name": "AdamW", "betas": [0.9, 0.98], "eps": 1e-8, "weight_decay": 0.01},
  "lr": {"peak": 5e-4, "schedule": "inverse_sqrt", "warmup_steps": 1000},
  "batch": {"tokens_per_batch": 4096, "grad_accum": 1},
  "budget": {"token_budget": 8500000, "wallclock_cap_min": 100, "budget_truncated": false},
  "training": {
    "steps": 0, "tokens_seen": 0, "epochs": 0.0, "duration_sec": 0.0,
    "tokens_per_sec": 0.0, "peak_rss_mb": 0.0,
    "final_train_loss": 0.0, "best_val_loss": 0.0, "best_step": 0,
    "diverged": false, "loss_spikes_per_1k": 0.0,
    "checkpoint_sha256": "..."
  },
  "params": {"total": 0, "non_embedding": 0},
  "decoding": {"algorithm": "mask_predict", "iterations": 10, "length_beam": 3, "beam": 1},
  "metrics": {
    "bleu": 0.0, "bleu_signature": "nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.x",
    "chrf_pp": 0.0, "ibleu": 0.0,
    "rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0,
    "bertscore_f1_rescaled": 0.0, "bertscore_f1_raw": 0.0, "bertscore_hash": "...",
    "sim_ref": 0.0, "sim_src": 0.0,
    "sari": null, "coverage": null,
    "em_strict": 0.0, "em_norm": 0.0, "copy_rate": 0.0,
    "rep_consec_word": 0.0, "rep_consec_bpe": 0.0, "rep_sent_frac": 0.0,
    "distinct_1": 0.0, "distinct_2": 0.0, "mean_len_ratio": 0.0,
    "ppl_distilgpt2": 0.0, "ppl_ref": 0.0, "ppl_ratio": 0.0, "lt_errors_per_100w": null,
    "bootstrap_ci95": {"bleu": [0.0, 0.0], "...": null}
  },
  "efficiency": {
    "torch_threads": 8, "interop_threads": 1,
    "latency_bs1_ms": {"median": 0.0, "p90": 0.0, "mean": 0.0},
    "bs32_sentences_per_sec": 0.0, "bs32_tokens_per_sec": 0.0,
    "peak_wset_mb": 0.0, "peak_wset_over_baseline_mb": 0.0,
    "seq_steps": 0.0, "decoder_passes": 0.0
  },
  "hardware": {"cpu": "13th Gen Intel(R) Core(TM) i7-1360P", "logical_cores": 16,
               "ram_gb": 15.69, "os": "Windows 10 (10.0.26300)",
               "python": "3.11.9", "torch": "2.11.0+cpu",
               "packages": {"sacrebleu": "...", "bert_score": "...", "transformers": "4.40.2",
                            "sentence_transformers": "5.1.0", "tokenizers": "0.19.1"}}
}
```

Validation (missing fields, type checks) runs automatically at write time. A JSON that fails validation is written to `experiments/results/invalid/`. **All tables, plots and the Pareto report are generated by `experiments/scripts/make_report.py` from these JSON files** (plus the `_outputs` jsonl for bootstrap). Numbers are never hand-copied into papers or reports. Every generated report states the list of exp_ids and the git commit it was built from.

---

## 10. Required baselines and parameter matching

| Slot | Model | Notes |
|---|---|---|
| 1 | AR Transformer | Encoder-decoder, teacher-forced, beam 4 (and greedy). Raw data (KD optional). Separate from the KD teacher. |
| 2 | Vanilla NAT | Gu et al. (2018)-style: encoder + length predictor + one-pass parallel decoder (copied or uniformly-mapped source embeddings as decoder input), argmax. |
| 3 | Mask-Predict | Ghazvininejad et al. (2019) CMLM: uniform masking during training, T = 10 iterations, length beam 3 at inference. |
| 4 | Ours without cross-encoder attention | |
| 5 | Ours with cross-encoder attention | |
| 6 | Ours with parallel branches | |
| 7 | Ours with refinement | |
| 8 | Best combined | Chosen by the tournament (Section 6) on val_small only. Frozen and committed before test. |

**Parameter matching:**
- Target **9.5M ± 5% total parameters** (tied embeddings counted once, vocab 8k) for slots 1–8. The reference config is d=256, 4 heads, FFN 1024, 4 encoder + 4 decoder layers (≈ 9.4M).
- Components that add parameters (cross-encoder attention, parallel branches, refinement heads, length predictor) are paid for by reducing, in order of preference, (1) FFN width, then (2) decoder depth. d_model and vocabulary stay fixed so embeddings are identical across models.
- `src/models/param_budget.py` prints the exact total and non-embedding counts. A run whose count falls outside the ±5% band refuses to start unless its config sets `param_budget_exempt: true` with a reason. In that case it is reported separately.
- A **size-scaled control**: if a variant cannot be matched within ±5% without distorting the architecture, also train the AR and Mask-Predict baselines at the variant's size (1 seed), so the gain is not just extra capacity.
- Reference rows, not counted as baselines: **copy-input** (output = source), the **KD teacher**, and for SARI the **identity** and **reference** rows.

---

## 11. Run order

1. Phase 0: environment check, `cpu_benchmark`, freeze threads and budgets.
2. Data: build processed splits, tokenizers and leakage reports for all three tasks plus the synthetic task. Commit the code (data files are not committed; their SHA256 is).
3. Synthetic sanity checks for all decoders (gate c).
4. QQP: AR teacher → distilled train_50k → tournament screening (1 seed) → top-4 + baselines at 3 seeds → freeze best combined.
5. QQP final: all 8 slots × {raw, kd} × 3 seeds on full train under the final token budget. Test evaluated once.
6. WikiAuto/ASSET and CommonGen: teacher → KD → 8 slots × the condition chosen on QQP (KD by default) × 3 seeds. Test evaluated once. Raw-condition runs for slots 2, 3 and 8 only, if budget remains.
7. `make_report.py` → tables, Pareto plots, statistical tests.

## 12. Verification status of facts in this document

| Fact | Status |
|---|---|
| HF ids, configs, split sizes, features, parquet format, revisions (QQP, GEM WikiAuto, ASSET, CommonGen ×2, PAWS, WikiText, MRPC) | **Verified** via datasets-server `/info` and the HF API, 2026-12-30 |
| CommonGen test targets hidden | **Verified** (`/first-rows` shows empty `target` / `references` for both `allenai/common_gen` and `GEM/common_gen`) |
| QQP official test labels hidden | **Not inspected**; this is standard GLUE practice (test labels are −1) |
| Average lengths | **Estimated** from 100–300 sampled rows per split |
| BPE token counts, throughput, epoch times, distillation time | **Estimated**, replaced by Phase 0 measurements |
| Licenses: CommonGen MIT, WikiText CC-BY-SA-3.0/GFDL, PAWS "free for any purpose" | **Verified** from HF metadata and dataset cards |
| WikiAuto / ASSET / Turk licenses | **Conflicting** sources (GEM card: BY-NC; `facebook/asset` tag: CC-BY-SA-4.0). Treated as non-commercial research use. |
| QQP license | **Not verified**: HF says "other", and secondary sources read the Quora ToS as non-commercial |
| Gigaword availability | **Verified unavailable** under `gigaword` / `Harvard/gigaword` without authentication |
| bert_score English baselines for distilbert-base-uncased and roberta-base | **Verified** (GitHub repo listing) |
| SARI unit-test value 26.95 | **From memory of the `evaluate` docs; not re-run** |
| ParaNMT on HF, XSum lengths | **Not checked** |

## 13. Deviation log

| Date | Section | Change | Reason |
|---|---|---|---|
| | | | |
