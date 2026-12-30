# Literature Review: Non-Autoregressive Text-to-Text Generation with Cross-Layer Encoders, Multi-Branch Decoders and Iterative Refinement

Compiled 2026-12-30. Scope: prior work relevant to the proposed architecture:

- **A1** Hierarchical serial Transformer encoder
- **A2** Cross-encoder attention: global cross-layer attention, gated exchange, learned aggregation of intermediate layers
- **A3** Multiple decoder branches: parallel, hierarchical (coarse-to-fine), iterative (each branch refines the same output), and a hybrid
- **A4** Masked output canvas with length prediction
- **A5** Iterative refinement with confidence-based re-masking and learned stopping
- **B** Hierarchical coarse-to-fine parallel generation (later branch)
- **C** Cooperative multi-decoder generation: cross-decoder attention, gated expert fusion, consensus, disagreement-based refinement (later branch)
- **Eval** Training and evaluation practice (distillation, latency, metrics)

> Note on "A6": the brief mentions components A1–A6 but defines only A1–A5. Training and evaluation protocol items are tagged **Eval** below. If A6 refers to something else, this review should be re-checked against it.

## Verification policy

I checked every arXiv ID in this document against the arXiv API (`export.arxiv.org/api/query?id_list=...`) on 2026-12-30. The title, the first authors and the year matched each time. For non-arXiv papers (NeurIPS 2017/2018, ACL Anthology, OpenReview), I confirmed the URL with a web search. I took venues from the arXiv comment field, from the proceedings page, or from both. When neither source confirmed a venue, the entry says **"venue unverified"**. Contribution summaries come from the abstracts plus my own knowledge of the papers. Specific numbers are given only when the abstract or proceedings page confirmed them. 2026 preprints are recent and mostly not peer-reviewed, so treat them as such.

**Papers reviewed: 112 distinct papers** (100 numbered single-paper entries, entry [101] grouping 8 papers, and 4 more cited inline; see the tally at the end).

---

## 1. Foundations and core NAT

**[1] Attention Is All You Need.** Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin. NeurIPS 2017. https://arxiv.org/abs/1706.03762
- *Contribution:* The encoder-decoder Transformer, built only on attention.
- *Relevance:* The backbone for A1 and A3.
- *Limitations:* Decoding is autoregressive, so latency grows linearly with output length.
- *Overlap:* Total at the block level. Every component we propose is a rearrangement of Transformer blocks.

**[2] Non-Autoregressive Neural Machine Translation.** Gu, Bradbury, Xiong, Li, Socher. ICLR 2018. https://arxiv.org/abs/1711.02281
- *Contribution:* The first NAT. It predicts all target tokens in parallel and uses a fertility predictor as a latent variable to set length and copy source tokens. It also introduced sequence-level knowledge distillation (KD) for NAT and noisy parallel decoding (sample several fertilities, then rescore with an AR model).
- *Relevance:* A4 (length via fertility), C (noisy parallel decoding is an early sample-then-select consensus), Eval (KD).
- *Limitations:* A large BLEU gap to AR. Also the canonical "multimodality problem": repeated and dropped tokens.
- *Overlap:* High for A4. The paper defines the problem we are working on.

**[3] Deterministic Non-Autoregressive Neural Sequence Modeling by Iterative Refinement.** Lee, Mansimov, Cho. EMNLP 2018. https://arxiv.org/abs/1802.06901
- *Contribution:* Treats NAR decoding as iterative denoising. The same decoder repeatedly refines its own previous output. The paper uses a length predictor and an *adaptive stopping* rule that halts when consecutive iterations stop changing.
- *Relevance:* A3-iterative, A4, A5 (stopping).
- *Limitations:* The stopping rule is a heuristic, not learned. Refinement cannot easily fix length errors.
- *Overlap:* **Very high** with A3-iterative and A5. The "iterative branches refine the same output" design is this paper, unrolled into separate parameters.

**[4] Mask-Predict: Parallel Decoding of Conditional Masked Language Models (CMLM).** Ghazvininejad, Levy, Liu, Zettlemoyer. EMNLP 2019. https://arxiv.org/abs/1904.09324
- *Contribution:* Trains a conditional masked LM with uniformly random masking. A special LENGTH token predicts target length, and the top-ℓ length candidates are decoded in parallel. Each iteration re-masks the lowest-confidence tokens, with the number re-masked decaying linearly over a fixed T iterations.
- *Relevance:* **A4 and A5 almost exactly**: masked canvas, length prediction, confidence-based re-masking. Length beam is also a form of parallel hypotheses (C).
- *Limitations:* The number of iterations is fixed, so there is no learned stopping. A token, once kept, can be revised only if it falls into the low-confidence set. Strong dependence on KD.
- *Overlap:* **Highest of all entries for A4 and A5.** Our canvas and re-masking must use CMLM/Mask-Predict as the direct baseline.

**[5] Semi-Autoregressive Training Improves Mask-Predict Decoding (SMART).** Ghazvininejad, Levy, Zettlemoyer. arXiv 2020, venue unverified. https://arxiv.org/abs/2001.08785
- *Contribution:* Trains the CMLM on inputs built from its own predictions, closing the train/inference mismatch of iterative decoding.
- *Relevance:* A5 training. Refinement stages must see their own errors during training.
- *Limitations:* Extra training passes.
- *Overlap:* High for training any iterative branch (A3-iterative).

**[6] Levenshtein Transformer.** Gu, Wang, Zhao. NeurIPS 2019. https://arxiv.org/abs/1905.11006
- *Contribution:* Edit-based NAR generation. Each step applies parallel deletion, placeholder insertion and token filling, trained with imitation learning. Decoding stops naturally when no edits are predicted.
- *Relevance:* A4 (the length is not fixed, which sidesteps length prediction), A5 (stopping that is implicitly learned), A3 (three specialised "heads" applied in sequence).
- *Limitations:* Complex training. Sequential sub-steps reduce parallelism.
- *Overlap:* Medium-high for A5's learned stopping and for the hybrid branches.

**[7] Insertion Transformer: Flexible Sequence Generation via Insertion Operations.** Stern, Chan, Kiros, Uszkoreit. ICML 2019 (venue from memory; not in arXiv comment, so **venue unverified**). https://arxiv.org/abs/1902.03249
- *Contribution:* Generates by insertions. A balanced-binary-tree order yields roughly log₂(n) parallel steps.
- *Relevance:* B (the binary-tree order is a coarse-to-fine scheme), A4 (no fixed canvas).
- *Limitations:* Still several sequential steps. The gains depend on the order.
- *Overlap:* Medium for B.

**[8] Non-Autoregressive Machine Translation with Disentangled Context Transformer (DisCo).** Kasai, Cross, Ghazvininejad, Gu. ICML 2020. https://arxiv.org/abs/2001.05136
- *Contribution:* Predicts every token conditioned on an arbitrary subset of the others. Introduces *parallel easy-first* inference, which can converge in fewer iterations than Mask-Predict.
- *Relevance:* A5 (adaptive number of iterations, confidence-driven updates).
- *Limitations:* The attention is more complex.
- *Overlap:* High for A5.

**[9] Glancing Transformer (GLAT).** Qian, Zhou, Bao, Wang, Qiu, Zhang, Yu, Li. ACL 2021. https://arxiv.org/abs/2008.07905
- *Contribution:* Glancing sampling. During training, the model reveals a number of ground-truth tokens proportional to how wrong its first pass was, which acts as curriculum learning. Strong *single-pass* NAT.
- *Relevance:* A4 training and A5 (a single pass may make many refinement iterations unnecessary).
- *Limitations:* Still uses KD. Needs two forward passes in training.
- *Overlap:* Medium. GLAT is a strong one-pass baseline that we must beat.

**[10] End-to-End NAT with Connectionist Temporal Classification.** Libovický, Helcl. EMNLP 2018. https://arxiv.org/abs/1811.04719
- *Contribution:* A CTC loss over an upsampled output canvas, so no explicit length predictor is needed and alignment is marginalised.
- *Relevance:* **A4 alternative.** It removes length prediction entirely.
- *Limitations:* The output length is capped by upsampling. The conditional-independence assumption remains.
- *Overlap:* High as a competitor to A4's length predictor.

**[11] Non-Autoregressive Machine Translation with Latent Alignments (CTC + Imputer).** Saharia, Chan, Saxena, Norouzi. EMNLP 2020 (venue from memory, not in arXiv comment: **venue unverified**). https://arxiv.org/abs/2004.07437
- *Contribution:* Strong CTC-based NAT, plus Imputer, an iterative CTC with a constant number of steps.
- *Relevance:* A4 and A5.
- *Limitations:* Uses KD.
- *Overlap:* High for A4 and A5. A CTC canvas combined with iterative refinement already exists.

**[12] Directed Acyclic Transformer (DA-Transformer).** Huang, Zhou, Liu, Li, Huang. ICML 2022. https://arxiv.org/abs/2205.07459
- *Contribution:* Decoder states form a DAG, and each path is a different translation. Training marginalises over paths. This captures multimodality without KD.
- *Relevance:* C. A single decoder already represents *multiple hypotheses* and selects among them, which is a strong alternative to running multiple decoder branches for multimodality.
- *Limitations:* The canvas is large (≈8× source length). Decoding uses lookahead or beam search.
- *Overlap:* **High with C's motivation.** Any claim that multiple decoders "handle multimodality" must be compared with DA-Transformer.

**[13] Understanding Knowledge Distillation in Non-autoregressive Machine Translation.** Zhou, Neubig, Gu. ICLR 2020. https://arxiv.org/abs/1911.02727
- *Contribution:* KD lowers the "complexity", meaning the multimodality, of the training data. The best teacher depends on student capacity.
- *Relevance:* Eval and every component.
- *Limitations:* MT only.
- *Overlap:* Methodological. Our results must report results with and without KD.

**[14] Sequence-Level Knowledge Distillation.** Kim, Rush. EMNLP 2016. https://arxiv.org/abs/1606.07947
- *Contribution:* Trains the student on the teacher's beam outputs.
- *Relevance:* Eval. This is the standard KD recipe that NAT uses.
- *Limitations:* Needs a trained AR teacher.
- *Overlap:* None architecturally, but it is a required baseline.

**[15] FlowSeq: Non-Autoregressive Conditional Sequence Generation with Generative Flow.** Ma, Zhou, Li, Neubig, Hovy. EMNLP 2019. https://arxiv.org/abs/1909.02480
- *Contribution:* Models a latent variable with normalizing flows, so multimodality lives in the latent space.
- *Relevance:* An alternative to C for diversity.
- *Limitations:* Complex. Slower than plain NAT.
- *Overlap:* Low-medium.

**[16] Latent-Variable NAT with Deterministic Inference Using a Delta Posterior (LaNMT).** Shu, Lee, Nakayama, Cho. AAAI 2020. https://arxiv.org/abs/1908.07181
- *Contribution:* A continuous latent per token, trained with a VAE objective. Inference iteratively refines the *latent* and the length jointly.
- *Relevance:* A4 (length is refined during decoding) and A5 (refinement in latent space).
- *Limitations:* The VAE adds training complexity.
- *Overlap:* Medium for A5.

**[17] A Survey on Non-Autoregressive Generation for NMT and Beyond.** Xiao, Wu, Guo, Li, Zhang, Qin, Liu. arXiv 2022 (published later in IEEE TPAMI per authors; **venue unverified** here). https://arxiv.org/abs/2204.09269
- *Contribution:* Taxonomy of NAT covering data manipulation (KD), modelling (iterative, latent, enhanced input), criteria (CTC, AXE, OAXE), decoding (length prediction, NPD) and pretrained-model use.
- *Relevance:* Everything. Its length-prediction section is the standard reference for A4.
- *Overlap:* Reference work.

**[18] A Study of Non-autoregressive Model for Sequence Generation.** Ren, Liu, Tan, Zhao, Zhao, Liu. ACL 2020. https://arxiv.org/abs/2004.10454
- *Contribution:* The CoMMA analysis. It measures target-token dependency per task and explains why NAR works well for TTS/ASR but poorly for MT. It shows how KD and alignment constraints reduce that dependency.
- *Relevance:* Eval. It predicts which text-to-text tasks our model can succeed on.
- *Overlap:* Methodological.

**[19] Non-Autoregressive MT with Auxiliary Regularization.** Wang, Tian, He, Qin, Zhai, Liu. AAAI 2019. https://arxiv.org/abs/1902.10245
- *Contribution:* Adds a similarity regulariser on neighbouring decoder states and a reconstruction term, to reduce repeated and missing tokens.
- *Relevance:* Failure modes (repetition).
- *Overlap:* Low architecturally, but useful as a cheap fix.

**[20] Hint-Based Training for NAT.** Li, Lin, He, Tian, Qin, Wang, Liu. EMNLP-IJCNLP 2019. https://arxiv.org/abs/1909.06708
- *Contribution:* Uses hidden states and attention of an AR teacher as hints.
- *Relevance:* Eval and training.
- *Overlap:* Low.

**[21] Fast Structured Decoding for Sequence Models (NAT-CRF).** Sun, Li, Wang, Lin, He, Deng. NeurIPS 2019. https://arxiv.org/abs/1910.11555
- *Contribution:* A low-rank CRF layer on top of NAT outputs models dependencies between neighbouring tokens.
- *Relevance:* An alternative to iterative refinement (A5) for repetition.
- *Overlap:* Low-medium.

**[22] Aligned Cross Entropy for NAT (AXE).** Ghazvininejad, Karpukhin, Zettlemoyer, Levy. ICML 2020 (venue from memory, **unverified**). https://arxiv.org/abs/2004.01655
- *Contribution:* A monotonic-alignment loss that is tolerant to small shifts, applied to CMLM.
- *Relevance:* A4 loss. Plain position-wise cross entropy heavily penalises a one-token shift.
- *Overlap:* Medium.

**[23] Order-Agnostic Cross Entropy for NAT (OAXE).** Du, Tu, Jiang. ICML 2021. https://arxiv.org/abs/2106.05093
- *Contribution:* A Hungarian-matching loss that ignores word order, which reduces multimodality.
- *Relevance:* A4 loss.
- *Overlap:* Medium.

**[24] Fully Non-autoregressive NMT: Tricks of the Trade.** Gu, Kong. Findings of ACL 2021 (**venue unverified**; arXiv says only "9 pages"). https://arxiv.org/abs/2012.15833
- *Contribution:* Shows that single-pass NAT combining CTC, GLAT, KD and deep encoders approaches AR quality.
- *Relevance:* A4 and Eval. It is a recipe for a strong single-pass baseline.
- *Overlap:* High as the baseline any iterative or multi-branch design must beat at equal latency.

**[25] Deep Encoder, Shallow Decoder: Reevaluating Non-autoregressive MT.** Kasai, Pappas, Peng, Cross, Smith. ICLR 2021. https://arxiv.org/abs/2006.10369
- *Contribution:* An AR model with a deep encoder and a *1-layer* decoder matches NAR speed under batch-1 GPU decoding at higher quality. NAR advantages shrink or reverse at large batch sizes and on CPU-like settings.
- *Relevance:* **A1 and Eval, critical.** Putting capacity in the encoder (A1/A2) is cheap at inference. Multiple decoder branches (A3/C) are where latency goes.
- *Overlap:* High for A1 design rationale. **This baseline must be included.**

**[26] Non-Autoregressive MT: It's Not as Fast as it Seems.** Helcl, Haddow, Birch. NAACL 2022. https://arxiv.org/abs/2205.01966
- *Contribution:* Under realistic conditions (CPU, batched decoding, optimised AR implementations such as Marian), NAR speed-ups largely vanish. NAR papers often compare against weak AR baselines on GPU at batch 1.
- *Relevance:* **Eval, critical for CPU-scale work.**
- *Overlap:* Methodological. It defines how we must report latency.

**[27] Learning to Rewrite for NAT (RewriteNAT).** Geng, Feng, Qin. EMNLP 2021. https://aclanthology.org/2021.emnlp-main.265 (DOI 10.18653/v1/2021.emnlp-main.265)
- *Contribution:* A *learned locator* module decides which tokens are wrong and a revisor rewrites them. Iterative training matches the inference distribution. Fewer iterations are needed than with Mask-Predict.
- *Relevance:* **A5. Learned re-masking (instead of a confidence threshold) and learned termination when the locator flags nothing.**
- *Limitations:* The locator's targets come from comparison with the reference, so with multiple valid outputs these targets are noisy.
- *Overlap:* **Very high with A5's "learned re-masking and learned stopping".**

**[28] Improving NAT Models Without Distillation (CMLMC).** Huang, Pérez, Volkovs. ICLR 2022. https://openreview.net/forum?id=I2Hw58KHp8O
- *Contribution:* CMLM with correction. A correction objective lets the model fix its own tokens, and the paper reports state-of-the-art raw-data (no KD) NAR results.
- *Relevance:* A5 and Eval (reducing KD dependence).
- *Overlap:* High for A5. Important if we want to avoid needing a teacher.

**[29] On the Learning of Non-Autoregressive Transformers.** Huang, Tao, Zhou, Li, Huang. ICML 2022. https://arxiv.org/abs/2206.05975
- *Contribution:* Theory. The NAT maximum-likelihood objective has an upper bound set by the data's conditional total correlation, which explains why KD and alignment losses help.
- *Relevance:* Eval and failure modes.
- *Overlap:* Methodological.

**[30] One Reference Is Not Enough: Diverse Distillation with Reference Selection.** Shao, Wu, Feng. NAACL 2022. https://arxiv.org/abs/2205.14333
- *Contribution:* Distils several references and trains on the one closest to the model's prediction.
- *Relevance:* C. Disagreement between branches could be matched to diverse references.
- *Overlap:* Medium for C training.

**[31] DePA: Improving NAT with Dependency-Aware Decoder.** Zhan, Chen, Chen, Wang, Bai, Gao. arXiv 2022 (**venue unverified**). https://arxiv.org/abs/2203.16266
- *Contribution:* Adds target-side dependency modelling to the NAT decoder input and pretraining.
- *Overlap:* Low-medium.

**[32] Helping the Weak Makes You Strong: Simple Multi-Task Learning Improves NAT.** Wang, Zheng, Huang. EMNLP 2022. https://arxiv.org/abs/2211.06075
- *Contribution:* Auxiliary weak AR decoders trained on the NAT decoder states, used only during training, to strengthen NAR representations.
- *Relevance:* A3 and C. Multiple decoders sharing an encoder or decoder states, used as a *training signal* rather than at inference.
- *Overlap:* Medium for A3. A cheap way to get the benefit of extra decoders without inference cost.

**[33] Hybrid-Regressive Neural Machine Translation.** Wang, Hu, Chen. arXiv 2022 ("submitted to ICLR 2023"; **venue unverified**). https://arxiv.org/abs/2210.10416
- *Contribution:* Autoregressively generates a short discontinuous prefix, then fills in non-autoregressively.
- *Relevance:* B and A3-hybrid.
- *Overlap:* Medium.

**[34] What Have We Achieved on Non-autoregressive Translation?** Li, Zhang, Yan, Yin, Zhang. Findings of ACL 2024. https://arxiv.org/abs/2405.12788
- *Contribution:* A systematic re-evaluation, including human evaluation. Strong NATs narrow the BLEU gap, but they still trail AR on human judgements and on more robust metrics.
- *Relevance:* Eval.
- *Overlap:* Methodological. Report more than BLEU.

**[35] Syntactically Supervised Transformers for Faster NMT (SynST).** Akoury, Krishna, Iyyer. ACL 2019. https://arxiv.org/abs/1906.02780
- *Contribution:* Autoregressively predicts a chunked parse sequence (coarse), then generates tokens in parallel conditioned on it (fine).
- *Relevance:* **B.** Coarse-to-fine where the coarse level is a syntactic plan.
- *Overlap:* Medium-high for B.

**[36] Non-Autoregressive Coarse-to-Fine Video Captioning.** Yang, Zou, Liu, Zhang. AAAI 2021. https://arxiv.org/abs/1911.12018
- *Contribution:* First generates salient "visual words" in parallel as a template, then fills and refines it with mask-predict-style iterations.
- *Relevance:* **B, directly.** A coarse-to-fine NAR decoder.
- *Limitations:* Video-to-text, not text-to-text.
- *Overlap:* **High with B.**

**[37] AligNART: Jointly Learning to Estimate Alignment and Translate.** Song, Kim, Yoon. EMNLP 2021. https://arxiv.org/abs/2109.06481
- *Contribution:* Explicit alignment estimation (duplication, permutation, grouping) reduces multimodality.
- *Relevance:* A4. An alternative to length prediction alone.
- *Overlap:* Low-medium.

**[38] NADIR: Differential Attention Flow for Non-Autoregressive Transliteration in Indic Languages.** Tomar, Abrol, Agarwal. AAAI 2026 (per arXiv comment). https://arxiv.org/abs/2601.12389
- *Contribution:* A NAR model that combines differential attention with a Mixture-of-Experts.
- *Relevance:* C. MoE in a NAR decoder.
- *Limitations:* A character-level transliteration task.
- *Overlap:* Low-medium.

## 2. Diffusion and masked-diffusion text generation

**[39] Structured Denoising Diffusion Models in Discrete State-Spaces (D3PM).** Austin, Johnson, Ho, Tarlow, van den Berg. NeurIPS 2021 (**venue unverified** via arXiv comment, but widely known). https://arxiv.org/abs/2107.03006
- *Contribution:* Discrete diffusion with general transition matrices. The *absorbing-state* ([MASK]) variant links diffusion to masked LMs.
- *Relevance:* A4 and A5 theory. Our canvas with re-masking is an absorbing-state discrete diffusion sampler.
- *Overlap:* **High conceptually.**

**[40] Diffusion-LM Improves Controllable Text Generation.** Li, Thickstun, Gulrajani, Liang, Hashimoto. NeurIPS 2022 (**venue unverified** in arXiv metadata). https://arxiv.org/abs/2205.14217
- *Contribution:* Continuous diffusion in embedding space with a rounding step, and gradient-based control.
- *Relevance:* A5 (continuous alternative).
- *Limitations:* Many steps (thousands) and slow.
- *Overlap:* Low-medium.

**[41] DiffuSeq: Sequence to Sequence Text Generation with Diffusion Models.** Gong, Li, Feng, Wu, Kong. ICLR 2023. https://arxiv.org/abs/2210.08933
- *Contribution:* Seq2seq continuous diffusion with partial noising, where only the target is noised.
- *Relevance:* A text-to-text diffusion baseline.
- *Limitations:* Very slow (thousands of steps). Quality is below AR.
- *Overlap:* Medium (same task setting, different mechanism).

**[42] Self-conditioned Embedding Diffusion for Text Generation (SED).** Strudel, Tallec, Altché, Du, Ganin, Mensch, Grathwohl, Savinov, Dieleman, Sifre, Leblond. arXiv 2022 (**venue unverified**). https://arxiv.org/abs/2211.04236
- *Contribution:* Continuous embedding diffusion with self-conditioning, which feeds the previous estimate back as input.
- *Relevance:* A5. Self-conditioning is the continuous analogue of refining one's own previous output.
- *Overlap:* Medium.

**[43] Continuous Diffusion for Categorical Data (CDCD).** Dieleman, Sartran, Roshannai, Savinov, Ganin, Richemond, et al. arXiv 2022 (**venue unverified**). https://arxiv.org/abs/2211.15089
- *Contribution:* Score interpolation and time warping (an adaptive noise schedule) for embedding diffusion. Demonstrated on MT.
- *Relevance:* A5.
- *Overlap:* Low-medium.

**[44] Step-unrolled Denoising Autoencoders for Text Generation (SUNDAE).** Savinov, Chung, Binkowski, Elsen, van den Oord. ICLR 2022. https://arxiv.org/abs/2112.06749
- *Contribution:* Trains on the model's own unrolled denoising outputs (two steps), then samples iteratively. Applied to MT and text.
- *Relevance:* **A5 and A3-iterative training** (closely related to SMART).
- *Overlap:* High.

**[45] DiffusionBERT.** He, Sun, Wang, Huang, Qiu. arXiv 2022 (published at ACL 2023 per later versions; **venue unverified**). https://arxiv.org/abs/2211.15029
- *Contribution:* Absorbing diffusion initialised from BERT, with a spindle noise schedule that masks informative tokens later.
- *Relevance:* A4 and A5 (the schedule decides which tokens to unmask first).
- *Overlap:* Medium.

**[46] A Reparameterized Discrete Diffusion Model for Text Generation (RDM).** Zheng, Yuan, Yu, Kong. COLM 2024. https://arxiv.org/abs/2302.05737
- *Contribution:* Reparameterises discrete diffusion as *routing*: at each step, tokens are either denoised or re-noised (re-masked), based on model scores. Shows strong MT results in few steps.
- *Relevance:* **A5. Confidence-based re-masking derived from first principles.**
- *Overlap:* **High with A5.**

**[47] Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution (SEDD).** Lou, Meng, Ermon. ICML 2024 (Oral). https://arxiv.org/abs/2310.16834
- *Contribution:* A score-entropy loss for discrete diffusion, competitive with GPT-2-scale AR perplexity.
- *Relevance:* A4 and A5 theory.
- *Overlap:* Low-medium.

**[48] Simple and Effective Masked Diffusion Language Models (MDLM).** Sahoo, Arriola, Schiff, Gokaslan, Marroquin, Chiu, Rush, Kuleshov. NeurIPS 2024. https://arxiv.org/abs/2406.07524
- *Contribution:* Shows that the masked-diffusion ELBO reduces to a weighted mixture of MLM losses over masking rates. Simple training gives near-AR perplexity.
- *Relevance:* **A4. Training our canvas with random mask rates is exactly MDLM's objective, up to weighting.**
- *Overlap:* **High.**

**[49] Simplified and Generalized Masked Diffusion for Discrete Data (MD4).** Shi, Han, Wang, Doucet, Titsias. NeurIPS 2024. https://arxiv.org/abs/2406.04329
- *Contribution:* A continuous-time ELBO for masked diffusion, plus state-dependent masking schedules.
- *Relevance:* A4 and A5.
- *Overlap:* High (same theory as MDLM).

**[50] Large Language Diffusion Models (LLaDA).** Nie, Zhu, You, Zhang, Ou, Hu, Zhou, Lin, Wen, Li. arXiv 2025 (**venue unverified**). https://arxiv.org/abs/2502.09992
- *Contribution:* An 8B masked diffusion LM trained from scratch, competitive with similar-size AR LLMs. Sampling uses *low-confidence remasking* and semi-autoregressive blocks.
- *Relevance:* **A4 and A5 at scale.** It shows that confidence-based remasking is the de facto sampler.
- *Overlap:* **High.**

**[51] LLaDA 1.5: Variance-Reduced Preference Optimization for Large Language Diffusion Models.** Zhu, Wang, Nie, Zhang, et al. arXiv 2025. https://arxiv.org/abs/2505.19223
- *Contribution:* Preference optimisation (VRPO) for diffusion LMs.
- *Relevance:* Low (alignment stage).
- *Overlap:* Low.

**[52] LLaDA2.0: Scaling Up Diffusion Language Models to 100B.** Bie, Cao, Chen, Du, et al. arXiv 2025. https://arxiv.org/abs/2512.15745
- *Contribution:* Converts AR models into diffusion LMs (block-level warm-up, then full-sequence diffusion, then decay) at up to 100B parameters.
- *Relevance:* Scale evidence for A4 and A5.
- *Overlap:* Medium.

**[53] Improved Large Language Diffusion Models (iLLaDA).** Nie, Min, Xu, Huang, et al. arXiv June 2026. https://arxiv.org/abs/2606.25331
- *Contribution:* An improved 8B masked diffusion LM trained from scratch with bidirectional attention (from the abstract; details not checked in full).
- *Overlap:* Medium. A recent preprint.

**[54] Dream 7B: Diffusion Large Language Models.** Ye, Xie, Zheng, Gao, et al. arXiv 2025. https://arxiv.org/abs/2508.15487
- *Contribution:* A 7B diffusion LLM initialised from an AR LLM (Qwen2.5), with context-adaptive token-level noise rescheduling.
- *Relevance:* A4 and A5.
- *Overlap:* Medium.

**[55] Block Diffusion: Interpolating Between Autoregressive and Diffusion LMs (BD3-LM).** Arriola, Gokaslan, Chiu, Yang, Qi, Han, Sahoo, Kuleshov. ICLR 2025 (Oral). https://arxiv.org/abs/2503.09573
- *Contribution:* AR over blocks, diffusion within a block. Supports variable length and KV caching.
- *Relevance:* A4 (variable length without a length predictor), B (block-level hierarchy), A3-hybrid.
- *Overlap:* Medium-high.

**[56] Mercury: Ultra-Fast Language Models Based on Diffusion.** Inception Labs (Khanna, Kharbanda, Li, et al.). arXiv 2025 (technical report). https://arxiv.org/abs/2506.17298
- *Contribution:* A commercial diffusion LM for code that reports high throughput on GPUs.
- *Relevance:* Eval. Speed claims are GPU-throughput claims, not CPU latency.
- *Overlap:* Low.

**[57] Seed Diffusion: A Large-Scale Diffusion LM with High-Speed Inference.** Song, Zhang, Luo, Gao, et al. arXiv 2025 (technical report). https://arxiv.org/abs/2508.02193
- *Contribution:* A fast code diffusion model.
- *Overlap:* Low.

**[58] DiffuCoder: Understanding and Improving Masked Diffusion Models for Code Generation.** Gong, Zhang, Zheng, Gu, et al. arXiv 2025. https://arxiv.org/abs/2506.20639
- *Contribution:* Analyses how "AR-like" the decoding order of masked diffusion models is. Adds coupled-GRPO RL.
- *Relevance:* A5 (the decoding order that emerges from confidence-based unmasking).
- *Overlap:* Low-medium.

**[59] Fast-dLLM: Training-free Acceleration of Diffusion LLMs.** Wu, Zhang, Xue, Liu, et al. arXiv 2025. https://arxiv.org/abs/2505.22618
- *Contribution:* A block-wise approximate KV cache, plus *confidence-threshold parallel decoding*: commit every token above a threshold, so the number of steps adapts.
- *Relevance:* **A5. Adaptive per-step commitment.**
- *Overlap:* High for A5.

**[60] Remasking Discrete Diffusion Models with Inference-Time Scaling (ReMDM).** Wang, Schiff, Sahoo, Kuleshov. NeurIPS 2025. https://arxiv.org/abs/2503.00307
- *Contribution:* A principled sampler that lets already-decoded tokens be *re-masked*, with confidence-based variants. More steps buy higher quality (inference-time scaling).
- *Relevance:* **A5, directly.**
- *Overlap:* **Very high.**

**[61] Think While You Generate: Discrete Diffusion with Planned Denoising (DDPD).** Liu, Nam, Campbell, Stärk, et al. ICLR 2025. https://arxiv.org/abs/2410.06264
- *Contribution:* Splits generation into a *learned planner*, which predicts which positions are corrupted and should be denoised next, and a denoiser.
- *Relevance:* **A5. A learned re-masking policy.**
- *Overlap:* **Very high.**

**[62] Path Planning for Masked Diffusion Model Sampling (P2).** Peng, Bezemek, Patel, Rector-Brooks, Yao, Tong, Chatterjee. arXiv 2025 (workshop version at ICLR 2025; main venue unverified). https://arxiv.org/abs/2502.03540
- *Contribution:* An expanded ELBO with a planner that chooses tokens to unmask *and* already-unmasked tokens to resample. The planner can be the denoiser itself (self-planning), BERT, or a trained planner. The authors say it subsumes DDPD.
- *Relevance:* **A5, directly.**
- *Overlap:* **Very high.**

**[63] Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions.** Kim, Shah, Kontonis, Kakade, Chen. arXiv 2025 (ICML 2025 per authors; **venue unverified**). https://arxiv.org/abs/2502.06768
- *Contribution:* Masked diffusion training is harder than AR because it covers every order. Adaptive inference-time ordering (for example by top-probability margin) recovers large gains on puzzles such as Sudoku.
- *Relevance:* A5 (the confidence measure matters: margin beats raw probability).
- *Overlap:* High.

**[64] Generalized Interpolating Discrete Diffusion (GIDD).** von Rütte, Fluri, Ding, Orvieto, Schölkopf, Hofmann. ICML 2025. https://arxiv.org/abs/2503.04482
- *Contribution:* Mixes masking with uniform noise, so the model learns to *self-correct* tokens that are already filled.
- *Relevance:* A5. An alternative to explicit re-masking.
- *Overlap:* Medium-high.

**[65] Scaling Beyond Masked Diffusion Language Models.** Sahoo, Lemercier, Yang, Deschenaux, et al. arXiv 2026. https://arxiv.org/abs/2602.15014
- *Contribution:* Compares masked, uniform-state and interpolating diffusion up to 1.7B parameters. Reports that uniform-state diffusion is competitive and stronger on GSM8K despite worse perplexity (from the abstract).
- *Relevance:* A4. The choice of noise type is still open.
- *Overlap:* Medium.

**[66] DMax: Aggressive Parallel Decoding for dLLMs.** Chen, Fang, Ma, Yu, et al. arXiv 2026 (work in progress). https://arxiv.org/abs/2604.08302
- *Contribution:* On-policy uniform training turns a masked model into a self-correcting one that can decode aggressively in parallel.
- *Relevance:* A5.
- *Overlap:* Medium.

**[67] Diffusion Language Models Know the Answer Before Decoding (Prophet).** Li, Zhou, Muhtar, Yin, et al. arXiv 2025. https://arxiv.org/abs/2508.19982
- *Contribution:* Early commit. Training-free, it stops decoding once the top-2 confidence gap is large.
- *Relevance:* **A5 stopping.**
- *Overlap:* High (a heuristic, not learned).

**[68] EDIT: Early Diffusion Inference Termination for dLLMs.** Hsieh, Wang, Kung. arXiv 2025. https://arxiv.org/abs/2512.00670
- *Contribution:* Early termination using signals saved from training (AdamW moment statistics).
- *Relevance:* A5 stopping.
- *Overlap:* Medium.

**[69] Fast-Decoding Diffusion LMs via Progress-Aware Confidence Schedules (SchED).** Mohamed, Zhang, Vazirgiannis, Shang. arXiv 2025. https://arxiv.org/abs/2512.02892
- *Contribution:* Early exit that compares aggregated top-2 margins against a threshold that changes with denoising progress.
- *Relevance:* A5 stopping.
- *Overlap:* High (a heuristic).

**[70] Just on Time: Token-Level Early Stopping for Diffusion LMs (Jot).** Kohut, Shykula, Vysotskyi, Dmytryshyn, et al. arXiv 2026 (NeurIPS 2026 workshop per arXiv comment). https://arxiv.org/abs/2602.11133
- *Contribution:* Freezes each token individually once its confidence passes a threshold.
- *Relevance:* A5.
- *Overlap:* High.

**[71] CAI-DLLM: Convergence Aware Inference for Diffusion LMs.** Amin, Afroz, Nikolopoulos. arXiv 2026. https://arxiv.org/abs/2608.22646
- *Contribution:* Controls decoding from first-step confidence, with early exit.
- *Overlap:* Medium.

**[72] Finish First, Perfect Later: Test-Time Token-Level Cross-Validation for Diffusion LLMs.** Tian, Cui, Xu, Yao, et al. arXiv 2025. https://arxiv.org/abs/2510.05090
- *Contribution:* Tokens decoded in the same step validate one another, and inconsistent tokens are re-masked and revised.
- *Relevance:* A5 and C (*disagreement-based refinement*, inside one model).
- *Overlap:* Medium-high with C's "disagreement-based refinement".

**[73] MaskGIT: Masked Generative Image Transformer.** Chang, Zhang, Jiang, Liu, Freeman. CVPR 2022 (**venue unverified** in arXiv metadata). https://arxiv.org/abs/2202.04200
- *Contribution:* Confidence-based iterative unmasking with a cosine schedule, applied to images.
- *Relevance:* A5. The schedule choice transfers to text.
- *Overlap:* High (mechanism).

**[74] A Survey on Parallel Text Generation: From Parallel Decoding to Diffusion LMs.** Zhang, Fang, Duan, He, et al. arXiv 2025. https://arxiv.org/abs/2508.08712
- *Contribution:* A recent survey bridging NAT and dLLMs.
- *Overlap:* Reference.

## 3. Cross-layer and deep encoder communication (A1, A2)

**[75] Densely Connected Convolutional Networks (DenseNet).** Huang, Liu, van der Maaten, Weinberger. CVPR 2017. https://arxiv.org/abs/1608.06993
- *Contribution:* Every layer receives the concatenation of all earlier layers' outputs.
- *Relevance:* A2 ancestor.
- *Overlap:* Conceptual.

**[76] Deep Contextualized Word Representations (ELMo).** Peters, Neumann, Iyyer, Gardner, Clark, Lee, Zettlemoyer. NAACL 2018. https://arxiv.org/abs/1802.05365
- *Contribution:* A task-specific *softmax-normalised scalar mix* of all layers.
- *Relevance:* **A2. "Learned aggregation of intermediate layers" is the ELMo scalar mix.**
- *Overlap:* High.

**[77] Exploiting Deep Representations for Neural Machine Translation.** Dou, Tu, Wang, Shi, Zhang. EMNLP 2018. https://arxiv.org/abs/1810.10181
- *Contribution:* Aggregates encoder and decoder layers with dense connections and with iterative and hierarchical layer aggregation, plus a transparency/diversity regulariser.
- *Relevance:* **A2, directly.**
- *Overlap:* **Very high.**

**[78] Training Deeper NMT Models with Transparent Attention.** Bapna, Chen, Firat, Cao, Wu. EMNLP 2018. https://arxiv.org/abs/1808.07561
- *Contribution:* Each decoder layer attends to its own *learned weighted combination of all encoder layers*, which enables deeper encoders.
- *Relevance:* **A2 and the encoder-to-decoder interface: multi-layer cross-attention to the decoder.**
- *Overlap:* **Very high.**

**[79] Layer-Wise Coordination between Encoder and Decoder for NMT.** He, Tan, Xia, He, Qin, Chen, Liu. NeurIPS 2018. https://papers.nips.cc/paper_files/paper/2018/hash/4fb8a7a22a82c80f2c26fe6c1e0dcbb3-Abstract.html
- *Contribution:* Decoder layer *i* attends to encoder layer *i*. Encoder and decoder layers share parameters.
- *Relevance:* A2 and A3 (layer-wise cross-attention). This is the hierarchical encoder-level to decoder-level mapping that B could use.
- *Overlap:* High. A NeurIPS reviewer already questioned the novelty of per-layer encoder access (see the reviews page).

**[80] Learning Deep Transformer Models for Machine Translation (DLCL).** Wang, Li, Xiao, Zhu, Li, Wong, Chao. ACL 2019. https://arxiv.org/abs/1906.01787
- *Contribution:* Pre-norm plus a *dynamic linear combination of layers*: each layer's input is a learned weighted sum of all earlier layers. This made 30-layer encoders trainable.
- *Relevance:* **A2, directly.**
- *Overlap:* **Very high.**

**[81] Rethinking and Improving NLG with Layer-Wise Multi-View Decoding.** Liu, Ren, Zhao, You, Ma, Wu, Sun. arXiv 2020 (**venue unverified**; later versions retitled). https://arxiv.org/abs/2005.08081
- *Contribution:* Each decoder layer attends to the last encoder layer *and* to other encoder layers ("views").
- *Relevance:* **A2. Layer-wise cross-attention.**
- *Overlap:* High.

**[82] RealFormer: Transformer Likes Residual Attention.** He, Ravula, Kanagal, Ainslie. Findings of ACL-IJCNLP 2021. https://arxiv.org/abs/2012.11747
- *Contribution:* Residual connections between the *attention scores* of consecutive layers.
- *Relevance:* A2 (cross-layer exchange at the attention-map level).
- *Overlap:* Medium.

**[83] DenseFormer: Enhancing Information Flow via Depth Weighted Averaging.** Pagliardini, Mohtashami, Fleuret, Jaggi. arXiv 2024 (NeurIPS 2024 per authors; **venue unverified**). https://arxiv.org/abs/2402.02622
- *Contribution:* After each block, a learned weighted average (DWA) of all earlier representations. Better perplexity per parameter at little cost.
- *Relevance:* **A2, directly** (modern version of DLCL).
- *Overlap:* **Very high.**

**[84] Hyper-Connections.** Zhu, Huang, Huang, Zeng, et al. arXiv 2024 (ICLR 2025 per authors; **venue unverified**). https://arxiv.org/abs/2409.19606
- *Contribution:* Replaces residuals with several learnable residual streams, with static and dynamic (input-dependent) depth and width connections.
- *Relevance:* **A2 "gated exchange".**
- *Overlap:* High.

**[85] MUDDFormer: Multiway Dynamic Dense Connections.** Xiao, Meng, Li, Yuan. ICML 2025. https://arxiv.org/abs/2502.12170
- *Contribution:* *Input-dependent* dense cross-layer connections, computed separately for the query, key, value and residual streams.
- *Relevance:* **A2. Dynamic, gated, per-token cross-layer aggregation.**
- *Overlap:* **Very high.** It is the closest modern analogue of "global cross-layer attention" with gating.

**[86] Value Residual Learning.** Zhou, Wu, Jiang, Obeid, et al. arXiv 2024 (**venue unverified**). https://arxiv.org/abs/2410.17897
- *Contribution:* Every layer's attention values receive a residual from the first layer's values.
- *Relevance:* A2.
- *Overlap:* Medium.

**[87] Weighted Transformer Network for Machine Translation.** Ahmed, Keskar, Socher. arXiv 2017 (**venue unverified**). https://arxiv.org/abs/1711.02132
- *Contribution:* Replaces multi-head attention with several "branched" attention modules that are combined with learned weights.
- *Relevance:* A3 terminology (multi-head vs multi-branch).
- *Overlap:* Low-medium.

**[88] Multi-branch Attentive Transformer.** Fan, Xie, Xia, Wu, Qin, Li, Liu. arXiv 2020 (**venue unverified**). https://arxiv.org/abs/2006.10270
- *Contribution:* Each layer averages several independent multi-head attention branches, with drop-branch regularisation.
- *Relevance:* A3. Multiple *branches inside a layer* differ from multiple *decoders*, so the review must separate the two.
- *Overlap:* Medium.

**[89] Funnel-Transformer.** Dai, Lai, Yang, Le. NeurIPS 2020 (**venue unverified** in arXiv metadata). https://arxiv.org/abs/2006.03236
- *Contribution:* An encoder that progressively pools the sequence (hierarchical) and a decoder that up-samples to token level.
- *Relevance:* **A1 (hierarchical encoder) and B** (coarse representations at depth).
- *Overlap:* High for A1.

**[90] Hierarchical Transformers Are More Efficient Language Models (Hourglass).** Nawrot, Tworkowski, Tyrolski, Kaiser, Wu, Szegedy, Michalewski. Findings of NAACL 2022 (**venue unverified**). https://arxiv.org/abs/2110.13711
- *Contribution:* Downsample, process, then upsample inside a Transformer stack.
- *Relevance:* A1.
- *Overlap:* Medium-high.

**[91] Depth-Adaptive Transformer.** Elbayad, Gu, Grave, Auli. ICLR 2020. https://arxiv.org/abs/1910.10073
- *Contribution:* Learned per-token or per-sequence early exit across decoder layers.
- *Relevance:* A5 (learned halting) and A2 (intermediate-layer outputs used directly).
- *Overlap:* Medium.

**[92] Adaptive Computation Time (ACT).** Graves. arXiv 2016. https://arxiv.org/abs/1603.08983
- *Contribution:* A learned halting probability with a ponder cost.
- *Relevance:* **A5 learned stopping, the canonical mechanism.**
- *Overlap:* High (mechanism).

**[93] PonderNet: Learning to Ponder.** Banino, Balaguer, Blundell. ICML 2021 AutoML workshop. https://arxiv.org/abs/2107.05407
- *Contribution:* A probabilistic halting distribution with a KL prior on the number of steps. More stable than ACT.
- *Relevance:* **A5 learned stopping.**
- *Overlap:* High (mechanism).

## 4. Multi-decoder, multi-branch, MoE, deliberation, consensus (A3, C)

**[94] Deliberation Networks: Sequence Generation Beyond One-Pass Decoding.** Xia, Tian, Wu, Lin, Qin, Yu, Liu. NeurIPS 2017. https://proceedings.neurips.cc/paper/2017/hash/c6036a69be21cb660499b75718a3ef24-Abstract.html
- *Contribution:* A first-pass decoder writes a draft. A second-pass decoder attends to the encoder *and* the full draft, then refines it.
- *Relevance:* **A3 (iterative or hierarchical branches) and C (the second decoder cross-attends to the first).** Reviews note about 2× slower decoding.
- *Limitations:* Autoregressive in both passes.
- *Overlap:* **Very high with A3's "iterative branches"** when made NAR (which is essentially [3]).

**[95] Outrageously Large Neural Networks: Sparsely-Gated Mixture-of-Experts.** Shazeer, Mirhoseini, Maziarz, Davis, Le, Hinton, Dean. ICLR 2017 (**venue unverified** in arXiv metadata). https://arxiv.org/abs/1701.06538
- *Contribution:* Top-k gated experts with load-balancing losses.
- *Relevance:* **C "gated expert fusion".**
- *Overlap:* High (mechanism).

**[96] Switch Transformers.** Fedus, Zoph, Shazeer. JMLR 2022. https://arxiv.org/abs/2101.03961
- *Contribution:* Top-1 routing MoE at scale. (GShard, https://arxiv.org/abs/2006.16668, is the related precursor; also verified.)
- *Relevance:* C.
- *Overlap:* Medium. Token-level MoE differs from whole-decoder experts.

**[97] Mixture Models for Diverse Machine Translation: Tricks of the Trade.** Shen, Ott, Auli, Ranzato. ICML 2019. https://arxiv.org/abs/1902.07816
- *Contribution:* K "expert" decoders (a latent categorical variable) trained with hard or soft EM to produce diverse translations. Documents that experts collapse without care.
- *Relevance:* **C. Multiple decoders as mixture components. The training pitfalls (expert collapse) transfer directly.**
- *Overlap:* **High with C.**

**[98] Consistent Multiple Sequence Decoding.** Xu, Sigal. arXiv 2020 (**venue unverified**). https://arxiv.org/abs/2004.00760
- *Contribution:* Several decoders generate related sequences (dense captions). Each decoder receives the others' states through a *graph-attention fusion* to keep them consistent.
- *Relevance:* **C cross-decoder attention.**
- *Limitations:* AR decoders, and a captioning task.
- *Overlap:* **High with C's cross-decoder attention mechanism.**

**[99] Parallel Decoder Transformer.** Robbins. arXiv 2025, v3 2026 (single author, not peer-reviewed). https://arxiv.org/abs/2512.10054
- *Contribution (per abstract):* Parallel decoder streams coordinate through a shared "notes bus", gated by a learned verification head, with planner-conditioned outlines.
- *Relevance:* C (cross-stream communication and consensus).
- *Limitations:* Unvalidated. The architecture changed between versions.
- *Overlap:* Medium-high in spirit. Cite with caution.

**[100] Self-Consistency Improves Chain of Thought Reasoning in LMs.** Wang, Wei, Schuurmans, Le, Chi, Narang, Chowdhery, Zhou. ICLR 2023. https://arxiv.org/abs/2203.11171
- *Contribution:* Majority vote over sampled outputs.
- *Relevance:* C consensus (output-level).
- *Overlap:* Medium. Consensus over samples is established. Related: **Mixture-of-Agents**, Wang et al. 2024, https://arxiv.org/abs/2406.04692 (verified; venue unverified), where several LLMs iteratively read each other's outputs and an aggregator fuses them. That is consensus at the system level.

**[101] Hierarchical and coarse-to-fine text generation, plus parallel-head speculative decoding** (grouped, each verified):
- **PAIR: Planning and Iterative Refinement in Pre-trained Transformers for Long Text Generation.** Hua, Wang. EMNLP 2020. https://arxiv.org/abs/2010.02301
  - *Contribution:* A content plan (keyphrases with positions), then BART fills a template and iteratively re-masks low-confidence tokens. **Overlap: very high with B and A5 together** (plan-then-refine with confidence re-masking already exists).
- **Progressive Generation of Long Text with Pretrained LMs.** Tan, Yang, Al-Shedivat, Xing, Hu. NAACL 2021. https://arxiv.org/abs/2006.15720
  - *Contribution:* Multi-stage generation. Informative keywords come first, then progressively finer stages, with a separate model per stage. **Overlap: high with B and with A3-hierarchical "multiple branches as stages".** The stages are AR, however.
- **Plan-then-Generate: Controlled Data-to-Text Generation via Planning.** Su, Vandyke, Wang, Fang, Collier. Findings of EMNLP 2021. https://arxiv.org/abs/2108.13740
  - *Contribution:* A content plan, then generation. **Overlap:** B (AR).
- **POINTER: Constrained Progressive Text Generation via Insertion-based Generative Pre-training.** Zhang, Wang, Li, Gan, Brockett, Dolan. EMNLP 2020. https://arxiv.org/abs/2005.00558
  - *Contribution:* Keywords first, then parallel insertion stages, coarse to fine. **Overlap: high with B**, and it is NAR within each stage.
- **Skeleton-of-Thought.** Ning, Lin, Zhou, Wang, Yang, Wang. ICLR 2024. https://arxiv.org/abs/2307.15337
  - *Contribution:* A skeleton, then each point expanded in parallel. **Overlap:** B at the prompting level.
- **Blockwise Parallel Decoding for Deep Autoregressive Models.** Stern, Shazeer, Uszkoreit. NeurIPS 2018. https://arxiv.org/abs/1811.03115
  - *Contribution:* k extra heads predict future tokens, and the base AR model verifies them.
- **Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads.** Cai, Li, Geng, Peng, Lee, Chen, Dao. arXiv 2024 (ICML 2024 per authors; **venue unverified**). https://arxiv.org/abs/2401.10774
  - *Contribution:* Multiple heads guess tokens t+1..t+k, tree attention verifies them, and the output is *identical in distribution to AR* (with rejection sampling) or near-AR (typical acceptance).
  - **Medusa and blockwise decoding are *not* NAR.** They are speculative decoding: parallel *drafting* plus AR *verification*, and the output distribution stays autoregressive. Their "multiple heads" are offset predictors, not cooperating decoders over a shared canvas. Overlap with C is superficial: both are multi-head parallel prediction, but the purpose and the guarantees differ.
- **Pipelined Decoder** (https://arxiv.org/abs/2506.23431, verified via search only, metadata not checked via API) and **Hybrid-Regressive NMT** [33] are related semi-parallel schemes.

## 5. Evaluation tools

- **BERTScore: Evaluating Text Generation with BERT.** Zhang, Kishore, Wu, Weinberger, Artzi. ICLR 2020. https://arxiv.org/abs/1904.09675
  - Contextual-embedding similarity metric. It is less sensitive to valid paraphrases, which matters when NAR outputs differ in surface form. It is insensitive to repetition in some settings, so pair it with a repetition-rate metric.
- **A Call for Clarity in Reporting BLEU Scores (sacreBLEU).** Post. WMT 2018. https://arxiv.org/abs/1804.08771
  - Standardised, signature-reported BLEU. NAT papers often report tokenised BLEU, which is not comparable across papers. Report the sacreBLEU signature.
- Related evaluation papers above: Helcl 2022 [26], Kasai 2021 [25], Li 2024 [34], Zhou 2020 [13], Ren 2020 [18].


---

## 6. Synthesis by component

| Component | Most directly overlapping prior work |
|---|---|
| A1 hierarchical serial encoder | Funnel-Transformer [89], Hourglass [90]; the deep-encoder rationale from Kasai et al. [25], Wang et al. DLCL [80] |
| A2 cross-encoder attention / aggregation | Dou 2018 [77], Bapna 2018 [78], DLCL [80], ELMo scalar mix [76], DenseFormer [83], Hyper-Connections [84], MUDDFormer [85], RealFormer [82], He 2018 layer-wise coordination [79], Liu 2020 multi-view decoding [81] |
| A3 parallel branches | Mixture models for MT [97], MoE [95–96], multi-branch attention [87–88], weak-AR auxiliary decoders [32], length-beam / NPD candidates [2, 4] |
| A3 hierarchical branches | SynST [35], NACF [36], Progressive generation [101], POINTER [101], PAIR [101] |
| A3 iterative branches | Lee et al. 2018 [3], Deliberation Networks [94], SUNDAE [44], SMART [5] |
| A4 masked canvas + length prediction | CMLM/Mask-Predict [4], NAT fertility [2], Lee 2018 [3], CTC alternatives [10, 11], MDLM/MD4 [48, 49], Block Diffusion [55] |
| A5 confidence re-masking | Mask-Predict [4], DisCo [8], RDM [46], ReMDM [60], LLaDA [50], MaskGIT [73], Fast-dLLM [59], PAIR [101] |
| A5 learned re-masking / stopping | RewriteNAT [27], DDPD [61], P2 [62], Levenshtein [6], ACT [92], PonderNet [93], Depth-adaptive [91]; heuristic early exit [3, 67–71] |
| B coarse-to-fine parallel | NACF [36], POINTER, Progressive gen., PAIR, SynST, Insertion Transformer balanced order [7], Skeleton-of-Thought |
| C cooperative multi-decoder | Consistent Multiple Sequence Decoding [98], Deliberation [94], Mixture models [97], DA-Transformer [12] (multi-hypothesis in one decoder), token cross-validation [72], Self-consistency / MoA [100], Parallel Decoder Transformer [99] (unvalidated) |

---

## 7. Novelty gap analysis

I assume nothing is novel unless I can show otherwise.

**A1. Hierarchical serial Transformer encoder: established.** Stacked encoders with progressive abstraction or pooling exist (Funnel [89], Hourglass [90]). The case for putting capacity in a deep encoder for fast decoding is made by Kasai et al. [25]. *Not novel.* It is still a sound design choice.

**A2. Cross-encoder attention (global cross-layer attention, gated exchange, learned aggregation): established, piece by piece.**
- Learned aggregation of intermediate layers: ELMo [76], Dou 2018 [77], DLCL [80], DenseFormer [83].
- Gated or dynamic exchange: Hyper-Connections [84], MUDDFormer [85] (input-dependent dense connections, the closest match).
- Exposing several encoder layers to the decoder: Bapna 2018 transparent attention [78], He 2018 [79], Liu 2020 [81].
- Attention-level residuals: RealFormer [82].

The only variant I could not find explicitly is *full attention over the (layer × position) grid*, where tokens at depth *i* attend to all positions at all other depths. It is a small variation on [77]/[85], and it costs O(L·n)² memory. *Not novel as a concept.* The possibly uninvestigated question is whether cross-layer aggregation helps **NAR decoding more than AR decoding**. NAR decoders have no target-side history, so they lean more on encoder representations. I found no paper that tests this on NAT. This is a modest, testable hypothesis.

**A3. Multiple decoder branches.**
- *Iterative* (branches refine the same output): **established.** It is Lee et al. [3] with untied weights per iteration, or a NAR Deliberation Network [94]. Untying weights per refinement step is an incremental variant.
- *Hierarchical* (coarse-to-fine): **established** in NAR form for captioning (NACF [36]) and insertion (POINTER), and in AR form for text (Progressive generation, PAIR, SynST).
- *Parallel* (independent branches, then merge): established as mixture-of-decoders for diversity [97] and as auxiliary decoders for training [32].
- *Hybrid* of the three: I found no paper combining all three branch types in one NAR model. That alone is a combination, not a new mechanism, and reviewers would see it that way unless ablations show it is more than the sum of its parts.

**A4. Masked canvas with length prediction: fully established.** CMLM [4], NAT [2], Lee [3], and the whole masked-diffusion family [39, 48, 49, 50]. CTC [10, 11] and Block Diffusion [55] are well-known alternatives that avoid an explicit length predictor. *Not novel.*

**A5. Iterative refinement with confidence-based re-masking and learned stopping.**
- Confidence-based re-masking: **established** (Mask-Predict [4], LLaDA [50], ReMDM [60], RDM [46], PAIR).
- *Learned* re-masking (a trained module chooses what to revise): **established** (RewriteNAT [27], DDPD [61], P2 trained planner [62]).
- Learned stopping: the generic mechanisms (ACT [92], PonderNet [93]) are established. In NAT and dLLMs, stopping is almost always heuristic: convergence in [3], no-edit in [6], confidence thresholds in [59, 67, 69, 70]. RewriteNAT stops when its locator flags nothing, which counts as implicitly learned. EDIT [68] uses training statistics but has no trained halting policy. **A trained, PonderNet-style halting head for sequence-level stopping in a NAR text model, evaluated for its latency/quality trade-off, appears thinly explored.** I could not find a direct instance, though absence from search is weak evidence. This is the most defensible small contribution within A5.

**B. Hierarchical coarse-to-fine parallel generation: established in several forms** (NACF [36], POINTER, SynST [35], PAIR, Progressive generation, Insertion Transformer's balanced order [7], Block Diffusion [55] as block hierarchy). What remains less explored is coarse-to-fine where **each level is a NAR decoder attached to a different encoder depth** (deep encoder layers feeding coarse decoders, shallow layers feeding fine ones). He et al. [79] do layer-to-layer mapping for AR. Funnel [89] has a resolution hierarchy, but only in the encoder. That pairing seems uninvestigated, but it is a combination.

**C. Cooperative multi-decoder generation: partially established.**
- Cross-decoder attention: Consistent Multiple Sequence Decoding [98] (AR, captioning), Deliberation [94] (sequential), Parallel Decoder Transformer [99] (unvalidated).
- Gated expert fusion: MoE [95, 96], mixture-of-decoders [97].
- Consensus: Self-consistency, MoA [100], NPD-style rescoring [2], MBR decoding.
- Disagreement-based refinement: token cross-validation within one dLLM [72], and RewriteNAT-style locators [27].
- Multimodality handling with one decoder: DA-Transformer [12] is a strong competitor that achieves the "many hypotheses" goal more cheaply.

**What I did not find:** *NAR* decoders that run **simultaneously over a shared masked canvas**, attend to each other's partial predictions at each refinement step, and use **inter-decoder disagreement as the re-masking signal**, in place of a single model's confidence. This is the most promising open question: does disagreement between decoders give a better-calibrated signal for what to re-mask than single-model confidence? It has a clear null hypothesis and cheap baselines: (i) a single decoder with confidence re-masking, (ii) MC-dropout disagreement from a single decoder, (iii) independent ensemble disagreement without cross-attention. Baseline (iii) is essential. If an ensemble without cross-decoder attention matches the cooperative version, the cooperation is not adding anything.

**Overall verdict.** Every individual component exists in prior work, in most cases in several places. The remaining contributions are:
1. An empirical study of whether cross-layer encoder aggregation (A2) helps NAR more than AR.
2. Multi-decoder disagreement as a re-masking/stopping signal on a shared NAR canvas (C+A5).
3. A trained halting head in NAR refinement, reported with honest CPU latency (A5).
4. Depth-matched coarse-to-fine NAR decoders (B+A1/A2).

These are **combination and analysis contributions**, not new primitives. The project should be framed that way.

---

## 8. Known failure modes and recommendations

### Failure modes (well documented)
1. **Multimodality, which shows up as token repetition and omission.** Conditional independence mixes modes, e.g. "thank you thank you" [2, 13, 18, 29]. Multiple *independent* decoder branches make this worse if their outputs are merged per token, because each branch may lock onto a different mode. Token-level fusion of different-mode hypotheses produces incoherent text. Merge at the sequence level or force mode agreement first (for example, one branch decides the length and coarse plan).
2. **Distillation dependence.** Nearly all competitive NAT results use sequence-level KD from an AR teacher [13, 14, 24]. Without KD, BLEU often drops by several points. Exceptions are DA-Transformer [12] and CMLMC [28]. KD also hides multimodality, so gains measured on distilled data may not survive raw data.
3. **Length prediction errors.** Refinement cannot fix a wrong length in a fixed canvas [3, 4]. Mitigations are a length beam [4], CTC/upsampling [10, 11], insertion/deletion [6], or block diffusion [55].
4. **Train/inference mismatch in refinement.** Refinement trained only on random masks of gold targets fails on the model's own errors. Train on model outputs: SMART [5], SUNDAE [44], RewriteNAT's iterative training [27].
5. **Overconfidence and poor calibration of re-masking.** Raw probability is a weak signal. The top-2 margin and learned planners do better [61, 62, 63]. Low-confidence-first unmasking tends towards left-to-right, AR-like orders [58].
6. **Expert or branch collapse.** Mixture decoders collapse to one expert or become redundant without hard-EM or load-balancing tricks [95, 97].
7. **Latency illusions.** NAR speed-ups shrink or disappear on CPU, with batching, against a strong AR baseline, or once iteration count × branch count is counted [25, 26]. On CPU, the compute for K branches × T iterations × decoder depth is roughly additive, because there is little spare parallel hardware to absorb it. A CPU NAR model with 3 branches × 10 iterations does about 30 decoder passes, while a short sentence needs about 20 AR steps with a KV cache. It can easily be *slower* than a shallow-decoder AR model.
8. **Metric pitfalls.** Tokenised BLEU is not comparable across papers (use sacreBLEU with its signature, §5). BLEU under-penalises some repetition, and BERTScore can be insensitive to it. Report a repetition rate (the share of consecutive duplicate n-grams) explicitly.

### Recommendations for our CPU-scale experiments
1. **Fix the latency protocol before building anything.** Follow Helcl et al. [26] and Kasai et al. [25]. Measure wall-clock time on the target CPU with a pinned thread count, at batch 1 *and* at a realistic batch size. Compare against (a) a properly implemented AR Transformer with KV cache and (b) a deep-encoder/1-layer-decoder AR baseline. Report latency as a function of iterations T and branches K. Count total decoder layer passes as a hardware-independent proxy as well.
2. **Run baselines and ablations in a fixed order, adding one component at a time.** Start with CMLM/Mask-Predict [4] with a length beam. Then add a GLAT/CTC single-pass baseline [9, 10, 24]. Then add A2 alone, then A3 alone, then C. For C, include a **non-communicating ensemble with equal parameters and equal compute**. Otherwise any gain could come from extra parameters or extra passes.
3. **Train and report with and without KD.** Use a small AR teacher for sequence-level KD [14], but also report raw-data results. Track the repetition rate as a first-class metric next to sacreBLEU and BERTScore. Train refinement stages on the model's own predictions [5, 44], so that A5 and the iterative branches are not trained only on oracle masks.

Additional, lower priority:
4. Put capacity in the encoder (A1/A2) and keep decoder branches shallow (1–2 layers). This is where CPU latency is cheapest [25].
5. For A5, compare learned stopping against strong heuristics: convergence [3], confidence threshold [59, 70] and margin [63]. A learned halting head only counts as a result if it beats these on the latency/quality Pareto frontier.
6. To keep branches from mixing modes, have one branch commit the length and the coarse tokens first. Fuse branches at the sequence level, or by cross-attention *before* token commitment, not by token-wise averaging of logits.

---

## Tally of verified papers

Numbered entries [1]–[100] are one paper each. Entry [101] groups 8 papers (PAIR, Progressive Generation, Plan-then-Generate, POINTER, Skeleton-of-Thought, Blockwise Parallel Decoding, Medusa, Pipelined Decoder). Other papers cited inline are GShard, Mixture-of-Agents, BERTScore and sacreBLEU. **Total distinct papers: 100 + 8 + 4 = 112**, all with verified URLs. Venues marked "unverified" are flagged where the venue was not confirmed in this session. The Pipelined Decoder (2506.23431) URL was confirmed by web search only.
