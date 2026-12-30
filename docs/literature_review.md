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

- **A6** Tied output head (input embedding matrix reused as the pre-softmax projection), as defined in ARCH (`mathematical_architecture.md` §7)

> Note on "A6" (corrected after the Stage 0 review, m16): an earlier draft said A6 was undefined. ARCH defines A6 as the tied output head. Weight tying is standard practice and is not a contribution: the Transformer [1] shares the embedding and pre-softmax weights, following Press & Wolf, "Using the Output Embedding to Improve Language Models", EACL 2017, https://arxiv.org/abs/1608.05859 (cited inline). Training and evaluation protocol items are tagged **Eval** below.
>
> Note on scope (added in revision): the project has since narrowed to one architecture, CEPR-Net (serial encoder, cross-depth communication, parallel branches on a shared NAR canvas, disagreement-guided refinement). Section 9 reviews the literature for those four components. Its novelty verdicts take precedence over §7 wherever the two differ.

## Verification policy

I checked every arXiv ID in this document against the arXiv API (`export.arxiv.org/api/query?id_list=...`) on 2026-12-30. The title, the first authors and the year matched each time. For non-arXiv papers (NeurIPS 2017/2018, ACL Anthology, OpenReview), I confirmed the URL with a web search. I took venues from the arXiv comment field, from the proceedings page, or from both. When neither source confirmed a venue, the entry says **"venue unverified"**. Contribution summaries come from the abstracts plus my own knowledge of the papers. Specific numbers are given only when the abstract or proceedings page confirmed them. 2026 preprints are recent and mostly not peer-reviewed, so treat them as such.

**Papers reviewed: 173 distinct papers.** Sections 1–8 have 112: 100 numbered single-paper entries, entry [101] grouping 8 papers, and 4 more cited inline. Section 9 adds 60 entries, [102]–[161]. Press & Wolf 2017 is cited inline in the A6 note. See the tally at the end.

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

**[24] Fully Non-autoregressive NMT: Tricks of the Trade.** Gu, Kong. Findings of ACL-IJCNLP 2021, pp. 120–133 (venue verified on the ACL Anthology page, 2026-12-30). https://arxiv.org/abs/2012.15833 ; https://aclanthology.org/2021.findings-acl.11/ ; DOI 10.18653/v1/2021.findings-acl.11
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

**[70] Just on Time: Token-Level Early Stopping for Diffusion Language Models (Jot).** Kohut, Shykula, Vysotskyi, Dmytryshyn, Khamula, Zakrzewski, Rynczak, Małecki, Rumezhak, Karpiv (author list of the current version, v4, 6 Dec 2026). arXiv 2026. The arXiv comment says "Accepted at the NeurIPS 2026 Workshop on Long-Context Foundation Models (LCFM)". https://arxiv.org/abs/2602.11133
- *Correction note (Stage 0 review, m14):* the earlier entry gave only the first four authors plus "et al." and left out Khamula. The reviewer's list (Kohut, Shykula, Khamula, Vysotskyi, Rumezhak, Karpiv) is the **v1** author list (11 Feb 2026). I checked both versions' arXiv metadata on 2026-12-30. Versions v2 to v4 add four authors, Dmytryshyn among them, so Dmytryshyn is a real author of the current version. Cite v4 with the full list above. A NeurIPS virtual-site listing is consistent with workshop acceptance, because workshop papers are listed there too. The label stays "workshop".
- *Contribution:* Freezes each token individually once its confidence passes a threshold.
- *Relevance:* A5.
- *Overlap:* High.

**[71] CAI-dLLM: Convergence Aware Inference for Diffusion Language Models.** Amin, Afroz, Nikolopoulos. Proceedings of the 19th International Natural Language Generation Conference (INLG 2026), Long Papers, pp. 93–112 (venue verified on the ACL Anthology page, 2026-12-30). https://aclanthology.org/2026.inlg-long.5/ ; arXiv: https://arxiv.org/abs/2608.22646. The arXiv and proceedings versions report speed-ups against different baselines, so cite the proceedings figures.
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

**[99] Parallel Decoder Transformer: Planner-Conditioned Latent Coordination for Model-Intrinsic Parallel Generation.** Robbins. arXiv 2025, cited at **v3 (18 Jul 2026)**, single author, not peer-reviewed. https://arxiv.org/abs/2512.10054v3. *Version note (Stage 0 review, m15):* the title changed between versions. v1 (Dec 2025) was "…: Model-Internal Parallel Decoding with Speculative Invariance via Note Conditioning", and v2 (Mar 2026) was "…: Planner-Seeded Latent Coordination for Synchronized Parallel Decoding". The summary below describes v3.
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
| A6 tied output head | Transformer [1] shared embedding/pre-softmax weights; Press & Wolf 2017 (inline, header note). Standard practice, not a contribution |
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

*Note added after the Stage 0 review (finding 8):* the reviewer found that the ARCH v0.1 experiments test the components this section judges not novel, and skip the ones it judges possibly novel (claims 1–3). Contribution 2 is now component 4 of CEPR-Net. Section 9 re-examines it against a much larger body of literature, and §9.7 gives the updated verdicts. Those verdicts supersede this list.

---

## 8. Known failure modes and recommendations

### Failure modes (well documented)
1. **Multimodality, which shows up as token repetition and omission.** Conditional independence mixes modes, e.g. "thank you thank you" [2, 13, 18, 29]. Multiple *independent* decoder branches make this worse if their outputs are merged per token, because each branch may lock onto a different mode. Token-level fusion of different-mode hypotheses produces incoherent text. Merge at the sequence level or force mode agreement first (for example, one branch decides the length and coarse plan). *(Added after the Stage 0 review, m16.)* This applies directly to ARCH Config 1, whose default fuses branches per token at the hidden-state level. ARCH should cite this failure mode and report a sequence-level coherence diagnostic, such as the repetition rate of each branch versus the fused output.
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

## 9. Focused review for CEPR-Net components

Added 2026-12-30. CEPR-Net (a working name, with no novelty claim) has four components:

- **(1)** a serial Transformer encoder;
- **(2)** cross-encoder / cross-depth communication;
- **(3)** K parallel decoder branches on a shared non-autoregressive output canvas;
- **(4)** **disagreement-guided iterative refinement**. Each branch k predicts p_k(·|position). A disagreement score picks the positions to re-mask and re-predict, possibly with a learned error-prediction head and learned stopping. Candidate scores are the generalised Jensen-Shannon divergence JSD = H(p̄) − (1/K)Σ_k H(p_k), which is the ensemble mutual-information/"epistemic" term, and argmax disagreement.

Component 4 gets the most depth. Entries keep the earlier format and continue the numbering at [102]. Verification followed the policy at the top of this document. I read arXiv metadata (title, authors, comment, date, abstract) from each arXiv abstract page on 2026-12-30. The `export.arxiv.org` API returned HTTP 429 (rate-limited) during this session, so I read the same metadata from the HTML `citation_*` tags. For non-arXiv items I used the ACL Anthology, PMLR or ICLR/ICML virtual pages, found via web search. "Venue unverified" means that neither arXiv nor a proceedings page confirmed the venue in this session. Earlier entries ([4], [27], [46], [60]–[63], [72], [92], [93] and others) are cross-referenced, not repeated.

### 9.1 Ensemble and committee disagreement as uncertainty

**[102] Query by Committee.** Seung, Opper, Sompolinsky. COLT 1992, pp. 287–294. DOI 10.1145/130385.130417 (confirmed via mlanthology/HUJI listings; ACM page not opened). https://mlanthology.org/colt/1992/seung1992colt-query
- *Contribution:* Trains a committee of learners on the same data and queries the input where they disagree most. For perceptron-type problems, the information gain per query stays finite, so generalisation error decays exponentially.
- *Relevance:* The origin of "committee disagreement signals where the model is wrong or uninformed", which is the core premise of component 4.
- *Limitations:* Toy models. Committee members are posterior samples, not jointly trained heads.
- *Overlap:* Conceptual ancestor. Our use (choose canvas positions to re-mask) is QBC applied to positions rather than to training inputs.

**[103] Bayesian Active Learning for Classification and Preference Learning (BALD).** Houlsby, Huszár, Ghahramani, Lengyel. arXiv 2011 (venue unverified; tech report). https://arxiv.org/abs/1112.5745
- *Contribution:* Selects queries by the mutual information between the prediction and the model parameters. This equals H[E_θ p] − E_θ H[p], i.e. "total entropy minus expected entropy".
- *Relevance:* **Our generalised JSD over K branches is exactly the BALD score with the branches as posterior samples.** We should call it that, not present it as a new score.
- *Limitations:* Assumes members approximate a posterior. Jointly trained shared-trunk heads may not.
- *Overlap:* Total for the formula.

**[104] Dropout as a Bayesian Approximation (MC dropout).** Gal, Ghahramani. ICML 2016. https://arxiv.org/abs/1506.02142
- *Contribution:* Dropout at test time gives approximate posterior samples, so T stochastic passes yield predictive entropy and mutual information.
- *Relevance:* **The mandatory single-model baseline for component 4.** MC-dropout disagreement from one decoder, at equal forward-pass cost, isolates whether K *trained* branches beat K *stochastic* passes.
- *Limitations:* Known to under-estimate epistemic uncertainty relative to deep ensembles [106, 118].
- *Overlap:* High as a competing source of "disagreement".

**[105] Deep Bayesian Active Learning with Image Data.** Gal, Islam, Ghahramani. ICML 2017, PMLR 70:1183–1192. https://arxiv.org/abs/1703.02910
- *Contribution:* Applies BALD, max-entropy and variation ratios with MC dropout to deep CNNs. Shows MI-based acquisition beats random.
- *Relevance:* Gives the menu of acquisition functions we should compare as re-masking scores: predictive entropy, MI/JSD and variation ratio (= argmax disagreement).
- *Limitations:* Image classification. Selection is for labelling, not for re-generation.
- *Overlap:* High for score design.

**[106] Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.** Lakshminarayanan, Pritzel, Blundell. NIPS 2017. https://arxiv.org/abs/1612.01474
- *Contribution:* Independently initialised networks trained in parallel, optionally with adversarial training. Their averaged prediction gives well-calibrated uncertainty that rivals or beats Bayesian NNs.
- *Relevance:* The gold standard for disagreement quality, and our "upper-bound" baseline: K fully independent NAR decoders, or whole models, at K× cost.
- *Limitations:* K× parameters and compute, which is a real cost on CPU.
- *Overlap:* High. Our K branches are a cheap approximation of this.

**[107] What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?** Kendall, Gal. NIPS 2017. https://arxiv.org/abs/1703.04977
- *Contribution:* Separates aleatoric (data) from epistemic (model) uncertainty and models aleatoric noise with a learned variance head.
- *Relevance:* Source of the split we must respect. A position can be uncertain because the target is genuinely multimodal (aleatoric; for NAT this is the multimodality problem) or because the model is uninformed (epistemic). Only the second is plausibly fixed by re-predicting.
- *Limitations:* Regression and segmentation focus.
- *Overlap:* Conceptual.

**[108] Decomposition of Uncertainty in Bayesian Deep Learning for Efficient and Risk-sensitive Learning.** Depeweg, Hernández-Lobato, Doshi-Velez, Udluft. ICML 2018, PMLR 80:1184–1193. https://arxiv.org/abs/1710.07283 ; https://proceedings.mlr.press/v80/depeweg18a.html
- *Contribution:* Formalises total = aleatoric + epistemic, with entropy of the mean = expected entropy + mutual information, and uses the epistemic term for active learning and risk-sensitive RL.
- *Relevance:* The decomposition behind our JSD. H(p̄) is total, mean H(p_k) is aleatoric and the JSD is epistemic. **Prediction for our experiment:** at positions where the target is ambiguous (paraphrase choices), mean H(p_k) is high and the JSD can be low. So JSD-guided re-masking should leave legitimately ambiguous positions alone, whereas entropy-guided re-masking will churn on them. This is a testable, literature-grounded hypothesis.
- *Limitations:* Bayesian NN with latent variables, regression settings.
- *Overlap:* Total for the formula.

**[109] Uncertainty Estimation in Autoregressive Structured Prediction.** Malinin, Gales. ICLR 2021. https://arxiv.org/abs/2002.07650
- *Contribution:* An ensemble-based framework for token- and sequence-level total, data and knowledge uncertainty in AR structured prediction (WMT'14 En-Fr, WMT'17 En-De, LibriSpeech). Introduces *reverse mutual information* and evaluates error detection and OOD detection with Monte-Carlo approximations over beam hypotheses.
- *Relevance:* **The closest methodological template for evaluating component 4's signal.** It defines token-level ensemble MI for seq2seq and evaluates it as an error/OOD detector. It also shows that knowledge-uncertainty measures behave differently from total-uncertainty measures in structured outputs.
- *Limitations:* AR only. Uses the uncertainty for detection, not to steer decoding.
- *Overlap:* High for measurement. None for the decoding-control use.

**[110] Quantifying Aleatoric and Epistemic Uncertainty in Machine Learning: Are Conditional Entropy and Mutual Information Appropriate Measures?** Wimmer, Sale, Hofman, Bischl, Hüllermeier. UAI 2023. https://arxiv.org/abs/2209.03302
- *Contribution:* Argues that the entropy/MI decomposition violates several desirable properties, e.g. MI can be maximal or minimal in counter-intuitive configurations.
- *Relevance:* A caution: the JSD is not guaranteed to be a "pure epistemic" signal. Report it as an empirical score and validate it against errors. Do not assume it.
- *Limitations:* Theoretical; no seq2seq experiments.
- *Overlap:* Methodological.

**[111] Why M Heads are Better than One: Training a Diverse Ensemble of Deep Networks (TreeNet).** Lee, Purushwalkam, Cogswell, Crandall, Batra. arXiv 2015 (venue unverified). https://arxiv.org/abs/1511.06314
- *Contribution:* Compares ensembling strategies, introduces **TreeNets** (shared lower layers, separate upper "heads") and ensemble-aware, diversity-encouraging losses. Shows parameter sharing can keep ensemble accuracy while cutting cost.
- *Relevance:* **The direct precedent for component 3 as a shared-trunk, multi-head ensemble** (shared encoder, K branches). It shows that how much is shared, and the training loss, determine diversity.
- *Limitations:* Image classification. Reports accuracy and oracle accuracy, not uncertainty quality.
- *Overlap:* High for the architecture pattern.

**[112] Stochastic Multiple Choice Learning for Training Diverse Deep Ensembles (sMCL).** Lee, Purushwalkam, Cogswell, Ranjan, Crandall, Batra. NeurIPS 2016 (venue from my knowledge; arXiv lists no venue; **venue unverified in this session**). https://arxiv.org/abs/1606.07839
- *Contribution:* A winner-take-all loss (only the best member per example gets gradient) produces specialised, diverse members.
- *Relevance:* A known way to force branch diversity. **Warning:** specialisation inflates disagreement for reasons unrelated to error. Under MCL, members disagree by design, so disagreement stops being an uncertainty signal. Branch-diversity tricks and disagreement-as-uncertainty pull in opposite directions.
- *Limitations:* Oracle-loss setting.
- *Overlap:* Medium (branch-training choice).

**[113] BatchEnsemble: An Alternative Approach to Efficient Ensemble and Lifelong Learning.** Wen, Tran, Ba. ICLR 2020 (ICLR virtual page). https://arxiv.org/abs/2002.06715
- *Contribution:* Each member's weights are a shared matrix times a per-member rank-one factor, giving ensembles at small extra parameter and memory cost.
- *Relevance:* A cheap-ensemble baseline for the branches. A BatchEnsemble decoder is an alternative to K separate branch stacks.
- *Limitations:* Members are highly correlated, so diversity is lower than in deep ensembles.
- *Overlap:* Medium.

**[114] Training Independent Subnetworks for Robust Prediction (MIMO).** Havasi, Jenatton, Fort, Liu, Snoek, Lakshminarayanan, Dai, Tran. ICLR 2021 (arXiv comment: ICLR camera-ready). https://arxiv.org/abs/2010.06610
- *Contribution:* One network takes M inputs and gives M outputs. Independent subnetworks emerge, giving ensemble benefits in a single forward pass.
- *Relevance:* The strongest evidence that one shared network *can* host functionally independent members. Members become independent only when their inputs are independent during training. That is a design lever for our branches: give each branch a different random mask or canvas corruption during training.
- *Limitations:* Image classification; capacity must be sufficient.
- *Overlap:* Medium-high (cheap ensemble mechanism).

**[115] Packed-Ensembles for Efficient Uncertainty Estimation.** Laurent, Lafage, Tartaglione, Daniel, Martinez, Bursuc, Franchi. ICLR 2023. https://arxiv.org/abs/2210.09184
- *Contribution:* Grouped convolutions pack independent members into one network, matching deep-ensemble uncertainty at lower cost.
- *Relevance:* Further evidence that **independence, not just multiplicity, is what produces useful disagreement**.
- *Limitations:* CNNs.
- *Overlap:* Low-medium.

**[116] Hydra: Preserving Ensemble Diversity for Model Distillation.** Tran, Veeling, Roth, Swiatkowski, Dillon, Snoek, Mandt, Salimans, Nowozin, Jenatton. ICML 2020 UDL workshop (per arXiv comment). https://arxiv.org/abs/2001.04694
- *Contribution:* Distils an ensemble into a shared body with multiple heads, each head matching one ensemble member, to preserve diversity that plain distillation to the mean destroys.
- *Relevance:* Shows that multi-head models keep diversity only when each head has its own target. **Relevant to KD:** if all branches are trained on the same distilled targets, they will tend to collapse.
- *Limitations:* Needs a teacher ensemble.
- *Overlap:* Medium.

**[117] Deep Ensembles: A Loss Landscape Perspective.** Fort, Hu, Lakshminarayanan. arXiv 2019 (venue unverified). https://arxiv.org/abs/1912.02757
- *Contribution:* Random initialisations reach functionally different modes, while subspace and sampling methods explore within one mode. This explains why deep ensembles are more diverse than approximate Bayesian methods.
- *Relevance:* Branches that share a trunk and the same initialisation scheme are closer to "one mode". Expect lower disagreement and weaker error signal than from independent models.
- *Overlap:* Methodological.

**[118] Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift.** Ovadia, Fertig, Ren, Nado, Sculley, Nowozin, Dillon, Lakshminarayanan, Snoek. NeurIPS 2019. https://arxiv.org/abs/1906.02530
- *Contribution:* Large benchmark of uncertainty methods (vanilla, temperature scaling, MC dropout, ensembles, SVI, last-layer methods) under shift. It uses ECE, Brier score, and accuracy-versus-confidence curves. Ensembles are most robust.
- *Relevance:* **The evaluation protocol to copy:** report calibration and selective-prediction curves for each uncertainty source, both in-domain and under shift.
- *Overlap:* Methodological.

**[119] On Calibration of Modern Neural Networks.** Guo, Pleiss, Sun, Weinberger. ICML 2017. https://arxiv.org/abs/1706.04599
- *Contribution:* Modern networks are miscalibrated. Temperature scaling fixes much of this. Introduces the now-standard ECE and reliability diagrams.
- *Relevance:* **A temperature-scaled confidence baseline** is the cheap competitor that a disagreement signal must beat. Calibration also matters for any threshold-based stopping rule.
- *Overlap:* Methodological.

**[120] (Implicit) Ensembles of Ensembles: Epistemic Uncertainty Collapse in Large Models.** Kirsch. TMLR (per arXiv comment). https://arxiv.org/abs/2409.02628
- *Contribution:* Argues and shows that epistemic uncertainty estimates can *collapse* as models grow, because implicit sub-ensembles within a large model converge to similar predictions.
- *Relevance:* Supports the specific failure we must watch for: **branch disagreement shrinking towards zero as training proceeds**, which makes the JSD uninformative. Track branch-pairwise JSD over training.
- *Limitations:* Recent; mostly analysis.
- *Overlap:* Methodological.

### 9.2 Token-level uncertainty and error detection in seq2seq / NMT

**[121] Findings of the WMT 2020 Shared Task on Quality Estimation.** Specia, Blain, Fomicheva, Fonseca, Chaudhary, et al. WMT 2020. https://aclanthology.org/2020.wmt-1.79/
- *Contribution:* Defines word-level QE: tag each MT output token OK/BAD (plus gaps), evaluated with MCC (F1-mult in earlier years).
- *Relevance:* **Word-level QE is exactly the "learned error-prediction head" task.** Its metric (MCC on OK/BAD) and its class imbalance are what our error head must be evaluated against.
- *Limitations:* Labels come from post-edits (TER alignment), not from reference mismatch.
- *Overlap:* High for the error-head formulation.

**[122] OpenKiwi: An Open Source Framework for Quality Estimation.** Kepler, Trénous, Treviso, Vera, Martins. ACL 2019 (System Demonstrations). https://arxiv.org/abs/1902.08646
- *Contribution:* Implements the winning word- and sentence-level QE systems from WMT 2015–18 (predictor-estimator and others).
- *Relevance:* The predictor-estimator architecture is a trained token-error detector on top of a translation-model encoder, i.e. a learned error head. It is a reference design.
- *Overlap:* High for the error head; it was used post hoc, not inside decoding.

**[123] Unsupervised Quality Estimation for Neural Machine Translation (glass-box QE).** Fomicheva, Sun, Yankovskaya, Blain, Guzmán, Fishel, Aletras, Chaudhary, Specia. TACL 2020. https://arxiv.org/abs/2005.10608
- *Contribution:* Uses the MT model's own uncertainty (softmax entropy, sequence probability, MC-dropout variance and expectation, attention entropy) as unsupervised QE. MC-dropout-based measures correlate with human judgements competitively with supervised QE.
- *Relevance:* **Direct evidence that model-internal disagreement (MC-dropout variance) detects translation errors.** It is the sentence-level, AR analogue of our position-level, NAR, branch-based signal. It is also a strong baseline family.
- *Limitations:* Mainly sentence-level, and AR.
- *Overlap:* High for the signal; none for decoding control.

**[124] Improving Back-Translation with Uncertainty-based Confidence Estimation.** Wang, Liu, Wang, Luan, Sun. EMNLP 2019. https://arxiv.org/abs/1909.00157
- *Contribution:* Word- and sentence-level confidence from MC-dropout model uncertainty is used to down-weight noisy synthetic data.
- *Relevance:* Word-level MC-dropout confidence in NMT used as an error proxy.
- *Overlap:* Medium.

**[125] Calibration of Encoder Decoder Models for Neural Machine Translation.** Kumar, Sarawagi. arXiv 2019 (venue unverified). https://arxiv.org/abs/1903.00802
- *Contribution:* NMT models are miscalibrated even with gold prefixes, driven by EOS miscalibration and suppressed attention uncertainty. Proposes recalibration.
- *Relevance:* Raw token confidence is a biased error signal in seq2seq. This is part of why a disagreement signal *could* help, and why a calibrated-confidence baseline is required.
- *Overlap:* Methodological.

**[126] On the Inference Calibration of Neural Machine Translation.** Wang, Tu, Shi, Liu. ACL 2020. https://arxiv.org/abs/2005.00963
- *Contribution:* Models trained with label smoothing are well calibrated on gold data but miscalibrated at inference, because of the train/inference discrepancy. Studies how calibration relates to translation errors.
- *Relevance:* The same discrepancy hits iterative NAR refinement: confidence on the model's own drafts differs from confidence on gold-masked inputs. **Evaluate uncertainty signals on the model's own drafts at each iteration, not on teacher-forced masks.**
- *Overlap:* Methodological.

**[127] Wat zei je? Detecting Out-of-Distribution Translations with Variational Transformers.** Xiao, Gomez, Gal. arXiv 2020 (venue unverified). https://arxiv.org/abs/2006.08344
- *Contribution:* A dropout-based Bayesian Transformer with a new uncertainty measure for long discrete output sequences that avoids the naive intractability.
- *Relevance:* Shows that aggregating token-level epistemic measures over long sequences needs care. This is relevant if our learned stopping uses an aggregate disagreement.
- *Overlap:* Low-medium.

**[128] Detecting Hallucinated Content in Conditional Neural Sequence Generation.** Zhou, Neubig, Gu, Diab, Guzmán, Zettlemoyer, Ghazvininejad. Findings of ACL 2021 (per arXiv comment). https://arxiv.org/abs/2011.02593
- *Contribution:* A token-level hallucination-detection task with annotated sets, and a detector fine-tuned on synthetic noised data.
- *Relevance:* Shows how to build **synthetic token-error labels** for training an error head, by corrupting references. This is also how RewriteNAT [27] and Token-Critic [135] train their locators.
- *Overlap:* Medium-high for error-head training data.

**[129] Learning Confidence for Transformer-based Neural Machine Translation.** Lu, Zeng, Zhang, Wu, Li. arXiv 2022 (venue unverified in this session). https://arxiv.org/abs/2203.11413
- *Contribution:* Learns an unsupervised confidence estimate jointly with NMT training, interpreted as "how many hints the model needs". It beats softmax confidence at failure prediction.
- *Relevance:* A learned per-token confidence head trained jointly with the translator: the closest NMT analogue of our "learned error head".
- *Overlap:* High for the error head.

**[130] Disentangling Uncertainty in Machine Translation Evaluation.** Zerva, Glushkova, Rei, Martins. EMNLP 2022. https://arxiv.org/abs/2204.06546
- *Contribution:* Shows MC dropout and deep ensembles for MT metrics are costly and cannot separate kinds of uncertainty. Proposes direct and heteroscedastic uncertainty predictors.
- *Relevance:* Argues that a **direct learned uncertainty predictor can match or beat ensemble disagreement at lower cost.** That is exactly the competitor our learned error head represents. The experiment should report disagreement-only, head-only, and combined.
- *Overlap:* Methodological.

### 9.3 Uncertainty-guided re-masking in NAR and masked-diffusion text, and the novelty check for component 4

Already in this review: confidence re-masking [4], RDM [46], ReMDM [60], learned planners/locators [27, 61, 62], margin/entropy ordering [63], and token cross-validation [72]. New entries:

**[131] Inference Strategies for Machine Translation with Conditional Masking.** Kreutzer, Foster, Cherry. EMNLP 2020. https://arxiv.org/abs/2010.02352
- *Contribution:* Formulates masked inference as a factorisation over partial sequences. Finds that a probability-threshold strategy beats Mask-Predict's linear schedule.
- *Relevance:* Threshold-based (adaptive) re-masking for CMLM NMT. A must-have confidence baseline next to Mask-Predict [4].
- *Overlap:* High (baseline).

**[132] Infusing Sequential Information into Conditional Masked Translation Model with Self-Review Mechanism.** Xie, Cui, Chen, Hu, Cui, Wang. COLING 2020. https://arxiv.org/abs/2010.09194
- *Contribution:* Adds a left-to-right-masked "self-review" pass in the same CMTM decoder that decides, autoregressively, whether each generated token should be replaced or kept.
- *Relevance:* **A second "view" of the same draft decides what to re-mask.** This is an early instance of "something other than the generator's own confidence chooses positions". The reviewer is AR and learned, not a disagreement among parallel branches.
- *Overlap:* Medium-high for "learned selector of positions to revise".

**[133] ENGINE: Energy-Based Inference Networks for Non-Autoregressive Machine Translation.** Tu, Pang, Wiseman, Gimpel. ACL 2020. https://arxiv.org/abs/2005.00850
- *Contribution:* Trains the NAR model as an inference network that minimises the energy of a pretrained AR teacher, instead of using distilled data.
- *Relevance:* Searched because the brief mentions energy-based refinement. **ENGINE does not use disagreement or re-masking.** It is a training objective in which an external scorer (the AR energy) shapes the NAR output. Not close to component 4.
- *Overlap:* Low.

**[134] MvSR-NAT: Multi-view Subset Regularization for Non-Autoregressive Machine Translation.** Xie, Li, Hu. arXiv 2021 (venue unverified). https://arxiv.org/abs/2108.08447
- *Contribution:* Forwards the same target under different mask strategies and enforces consistent predictions at shared masked positions. Adds EMA-model consistency.
- *Relevance:* The closest NAT work on **agreement between multiple views on the same canvas**. It *minimises* view disagreement as a training regulariser and does not use it at inference. If CEPR-Net adds a branch-consistency loss, this is the prior art, and it would directly reduce the disagreement signal component 4 relies on (see lesson L3).
- *Overlap:* Medium-high (training side).

**[135] Improved Masked Image Generation with Token-Critic.** Lezama, Chang, Jiang, Essa. ECCV 2022. https://arxiv.org/abs/2209.04439
- *Contribution:* An auxiliary transformer is trained to tell real tokens from generator-sampled tokens in masked-and-reconstructed images. During MaskGIT-style iterative sampling, the critic's score picks which tokens to keep and which to re-mask and resample.
- *Relevance:* **The cleanest prior art for a learned error head that drives re-masking in non-autoregressive iterative generation.** It is in images, and a separate critic gives the signal, not disagreement.
- *Overlap:* **High for the "learned error-prediction head" part of component 4.**

**[136] Informed Correctors for Discrete Diffusion Models.** Zhao, Shi, Chen, Druckmann, Mackey, Linderman. arXiv 2024 (venue unverified). https://arxiv.org/abs/2407.21243
- *Contribution:* A predictor-corrector sampler whose corrector is informed by the diffusion model and uses hollow transformers, to counter accumulated errors at few steps.
- *Relevance:* A principled "re-predict committed tokens" corrector. It is an alternative framing of refinement.
- *Overlap:* Medium.

**[137] Accelerated Sampling from Masked Diffusion Models via Entropy Bounded Unmasking (EB-Sampler).** Ben-Hamu, Gat, Severo, Nolte, Karrer. arXiv 2025 (venue unverified). https://arxiv.org/abs/2505.24857
- *Contribution:* Unmasks a variable number of tokens per step, with selection bounded by accumulated predictive entropy.
- *Relevance:* The canonical *entropy-based unmasking order/size* rule. An entropy baseline for component 4.
- *Overlap:* High (baseline).

**[138] Don't Settle Too Early: Self-Reflective Remasking for Diffusion Language Models (RemeDi).** Huang, Wang, Chen, Qi. arXiv 2025 (venue unverified). https://arxiv.org/abs/2509.23653
- *Contribution:* The DLM jointly predicts token distributions and **per-token confidence scores**. These decide what to unmask and what to re-mask. Trained with supervised and RL stages.
- *Relevance:* A learned, jointly trained re-masking head in a masked DLM. **Close prior art for our learned error head.**
- *Overlap:* High (error-head part).

**[139] Fine-Tuning Masked Diffusion for Provable Self-Correction (PRISM).** Kim, Kim, Lee, Pan, Kim, Kakade, Chen. arXiv 2025 (venue unverified). https://arxiv.org/abs/2510.01384
- *Contribution:* A plug-in, lightweight fine-tuning that learns per-token quality scores for any pretrained MDM. The lowest-quality tokens are re-masked at inference, with theoretical justification.
- *Relevance:* Same as [138]. It is a learned token-quality head for re-masking, and it is model-agnostic.
- *Overlap:* High (error-head part).

**[140] FlashDLM: Accelerating Diffusion Language Model Inference via Efficient KV Caching and Guided Diffusion.** Hu, Meng, Akhauri, Abdelfattah, Seo, Zhang, Gupta. ICLR 2026 (ICLR virtual page). https://arxiv.org/abs/2505.21467
- *Contribution:* Among other things, "Guided Diffusion": a dLLM proposes tokens, and they are committed only where a small frozen AR model's predictions **agree**, with a fallback of one token. No training.
- *Relevance:* **Cross-model agreement used as the commit criterion.** It is two heterogeneous models (dLLM and AR), used for unmasking, not for re-masking committed tokens.
- *Overlap:* **Medium-high with component 4's core idea** ("commit where predictors agree").

**[141] CORE: Context-Robust Remasking for Diffusion Language Models.** Zhai, Mollah, Wang, Shah. arXiv 2026. https://arxiv.org/abs/2602.04096
- *Contribution:* Argues that static confidence is myopic ("inconsistent tokens can appear confident"). It re-masks tokens whose predictions are brittle under targeted masked-context perturbations. Training-free.
- *Relevance:* **The prediction's instability across perturbed views decides re-masking.** This is a self-ensemble over context perturbations, conceptually the same family as disagreement over branches. Its stated motivation matches ours.
- *Overlap:* **High in spirit.** The ensemble members are perturbations, not trained branches.

**[142] Stability-Weighted Decoding for Diffusion Language Models.** Wu, Huang. arXiv 2026. https://arxiv.org/abs/2604.17068
- *Contribution:* A token's temporal instability (KL between consecutive steps' predictions) lower-bounds its mutual information with the remaining masked context. Unstable tokens are deferred.
- *Relevance:* A *temporal* disagreement signal, the same distribution compared across iterations, with an MI justification. A cheap competitor to cross-branch JSD, and free in any iterative sampler. **It should be a baseline.**
- *Overlap:* Medium-high.

**[143] Remask, Don't Replace: Token-to-Mask Refinement in Diffusion Language Models (T2M).** Yao. arXiv 2026 (single author). https://arxiv.org/abs/2604.18738
- *Contribution:* Training-free. Flags committed tokens whose probability under the model is low, resets them to [MASK], and reconstructs them later, rather than replacing them directly.
- *Relevance:* Confidence-based re-masking of committed tokens in dLLMs. A baseline.
- *Overlap:* High (baseline).

**[144] DualDiffusion: A Speculative Decoding Strategy for Masked Diffusion Models.** Goyal, Patel, Mittal, Laxman. arXiv 2026. https://arxiv.org/abs/2604.05250
- *Contribution:* A fast drafter runs several unmasking steps, then a slower verifier checks them. One of three verification rules re-masks positions where the **KL divergence between drafter and verifier distributions** exceeds a threshold, or does so with probability proportional to it. A confidence-based rule is also tested. (The KL rule was confirmed from the HTML full text; the abstract does not state it.)
- *Relevance:* **The most literal prior instance found of "re-mask where two predictors' distributions disagree"** in masked diffusion. The predictors are a drafter and a verifier of unequal quality, i.e. speculative decoding, not K peer branches. It uses pairwise KL, not a K-way JSD/MI, and has no epistemic interpretation.
- *Overlap:* **High for the mechanism "divergence between predictors → re-mask".**

**[145] Re-evaluating Confidence Remasking in Masked Diffusion Language Models.** Frković, Jazbec, Zhang, Naesseth, Bogunovic, Nalisnick. NeurIPS 2026 (per arXiv comment). https://arxiv.org/abs/2606.12232
- *Contribution:* Compares accuracy-compute Pareto frontiers of WINO, Saber and COVER against unmasking-only Fast-dLLM. Under greedy decoding, the remasking methods are on par with Fast-dLLM at common block lengths, and gains appear only at long blocks. The authors conclude that the **dLLM, not the remasking rule, is the bottleneck**. Remasked tokens are frequently re-predicted unchanged (per the paper's analysis, as surfaced by search; the abstract states the bottleneck conclusion).
- *Relevance:* **The most important cautionary result for component 4.** A better "where to re-mask" signal is worthless if the re-predictor reproduces the same token. Our experiment must measure the *change rate* and the *fix rate* of re-masked positions, not only detection quality.
- *Overlap:* Methodological, and critical.

**[146] CaRE: Compute-aware Remasking Evaluation Protocol for Masked Diffusion Language Models.** Shah, Chakraborty, Gupta. arXiv 2026. https://arxiv.org/abs/2607.24763
- *Contribution:* Seven remasking papers used incompatible settings. Standardising the actual number of function evaluations (NFE), metrics and temperature changes the strategy rankings.
- *Relevance:* **Compare re-masking strategies at matched NFE.** For us that means matched decoder-branch passes, because K branches cost K× per iteration.
- *Overlap:* Methodological.

**[147] Who Should Lead Decoding Now? Tracking Reliable Trajectories for Ensembling Masked Diffusion Language Models (TIE).** Yun, Park, Kim, Yang. arXiv 2026. https://arxiv.org/abs/2606.16281
- *Contribution:* Ensembles *different* MDLMs by tracking confidence dynamics over answer positions and relaying the more reliable partially denoised sequence across models. Training-free. Its related work surveys token-level distribution-averaging ensembles.
- *Relevance:* The closest "ensemble of masked-diffusion decoders on a shared canvas" work. It selects *which model leads* by confidence. It does **not** use inter-model disagreement to choose positions to re-mask.
- *Overlap:* Medium (multi-decoder on a shared canvas; different control signal).

**[148] Mean-Field Parallel Decoding for Discrete Diffusion Language Models.** Zoabi, Ali, Ringel, Wolf. arXiv 2026. https://arxiv.org/abs/2606.15805
- *Contribution:* Refines per-position commit scores with pairwise interactions derived from the predictive distributions, via a variational fixed point, to suppress conflicting simultaneous commitments.
- *Relevance:* Distribution-divergence-based commit control in a single model. A web-search summary says it uses JSD between predictive distributions; that detail is **unverified** from the abstract.
- *Overlap:* Low-medium.

**[149] PIG: Parallel Inconsistency Guidance for Accelerating Diffusion Language Models.** Fruytier, Xue, Shakkottai, Sanghavi. arXiv 2026. https://arxiv.org/abs/2610.17375
- *Contribution:* A small (~2M-parameter) auxiliary model trained to predict the inconsistency between parallel and sequential decoding. It sets how many tokens can be decoded in parallel.
- *Relevance:* A learned "error-risk" head controlling a NAR sampler. An analogue of our error head for the unmask-size decision.
- *Overlap:* Medium.

**[150] Uncertainty Quantification for Large Language Diffusion Models.** Vazhentsev, Smirnov, Li, Panov, Baldwin, Shelmanov. NeurIPS 2026 (per arXiv comment). https://arxiv.org/abs/2605.14570
- *Contribution:* The first systematic UQ study for LLDMs. Builds zero-shot signals from denoising (intermediate generations, **remasking dynamics**, denoising complexity) plus trajectory-based semantic dissimilarity. Proves that expected trajectory dissimilarity lower-bounds the training objective. Reaches sampling-based UQ at up to 100× lower cost.
- *Relevance:* The current reference for *evaluating* UQ in masked diffusion: sequence-level hallucination detection with PRR/AUROC-style metrics. It is a source of baselines that come free from the refinement trajectory.
- *Overlap:* Medium (UQ signals; used for detection, not control).

**[151] Learning When Diffusion Language Models Should Regenerate (DiVR).** Oh, Kim, Koo, Kim, Seo, Seol, Lee. arXiv 2026. https://arxiv.org/abs/2611.17320
- *Contribution:* On Sudoku, hidden-state probes detect wrong cells better than token confidence. **Re-masking an isolated error usually reproduces it when context is fixed.** Proposes a verifier trained on final correctness to decide when to regenerate a block.
- *Relevance:* Independent confirmation of [145]'s "re-predict reproduces the error" problem. It also supports a learned head over raw confidence.
- *Overlap:* Medium-high (learned regeneration control).

**[152] Revise, Don't Freeze: Sampler-Matched Training for Self-Correcting Masked Diffusion Language Models (D3IM/SCOPE).** Yu, Zhang, Fu, Liu, Dong, Ver Steeg. arXiv 2026. https://arxiv.org/abs/2606.01026
- *Contribution:* Identifies **preservation bias**: models tend to reproduce their own wrong committed tokens. Fixes it with self-conditioned post-training on prediction errors.
- *Relevance:* The training-side remedy for the bottleneck in [145, 151]. It parallels SMART [5] for NAT. Component 4 needs training on the model's own errors, or re-predictions will not change.
- *Overlap:* Methodological.

**[153] From Denoising Dynamics to Endpoint Uncertainty in Diffusion Language Models.** Lopez. arXiv 2026 (single author). https://arxiv.org/abs/2610.35425
- *Contribution:* Across 32,000 trajectories, stronger within-run convergence is associated with lower uncertainty across repeated final outputs.
- *Relevance:* Supports using within-trajectory convergence as a cheap stopping/uncertainty proxy. A heuristic competitor to learned stopping.
- *Overlap:* Low-medium.

**Novelty check for component 4: what I searched and what I found.** Queries included: multi-decoder disagreement in NAR; ensemble disagreement remasking diffusion; self-consistency masked diffusion token agreement; committee refinement in NAT; JSD/mutual-information remasking; MC-dropout Mask-Predict; epistemic-uncertainty unmasking order; two decoders that mutually mask disagreements; MaskGIT query-by-committee; ENGINE/energy refinement. Plainly:

- **No paper found** uses the disagreement among **K jointly trained parallel decoder branches of one NAR seq2seq model** (via K-way JSD/BALD-style mutual information or argmax disagreement) to choose canvas positions to re-mask. Absence from search is weak evidence. 2026 has seen a flood of remasking preprints, so this should be re-checked before writing up.
- **Close prior work exists for each half of the idea:**
  - (a) *Divergence between two predictors → re-mask:* DualDiffusion [144] (drafter–verifier KL), FlashDLM guided diffusion [140] (dLLM–AR agreement for commit), token cross-validation [72] (within-model consistency).
  - (b) *Instability across views → re-mask:* CORE [141] (context perturbations), Stability-Weighted [142] (across iterations), MvSR [134] (across masks, training only).
  - (c) *Learned error head → re-mask:* RewriteNAT [27], Self-Review [132], Token-Critic [135], RemeDi [138], PRISM [139], DDPD [61], P2 [62].
  - (d) *Ensembles of masked-diffusion decoders:* TIE [147].
  - (e) *The disagreement score itself:* BALD [103] / the Depeweg decomposition [108] / Malinin & Gales [109]. It is textbook, not new.
- **So the defensible novelty is narrow:** that *peer-branch epistemic disagreement* (JSD/MI, separated from aleatoric entropy) is a better re-masking signal than (i) single-model confidence or entropy, (ii) MC-dropout MI, (iii) temporal instability [142], and (iv) a learned error head, in a small NAR seq2seq model at matched compute. Also, possibly, that the aleatoric/epistemic split prevents churn on legitimately ambiguous positions. That is an *empirical analysis* contribution, not a new mechanism.

### 9.4 Learned stopping and halting

Already in this review: ACT [92], PonderNet [93], Depth-Adaptive Transformer [91], Lee et al. 2018 convergence stopping [3], Levenshtein no-edit stopping [6], and dLLM early exit [67]–[71]. New entries:

**[154] Universal Transformers.** Dehghani, Gouws, Vinyals, Uszkoreit, Kaiser. ICLR 2019. https://arxiv.org/abs/1807.03819
- *Contribution:* A weight-shared, recurrent-in-depth Transformer with per-position ACT-style dynamic halting.
- *Relevance:* The standard per-position learned halting in a Transformer. Our refinement loop is recurrent over the canvas, so UT-style per-position halting is a direct design option. It overlaps with the per-token freezing in Jot [70].
- *Overlap:* High (mechanism).

**[155] PALBERT: Teaching ALBERT to Ponder.** Balagansky, Gavrilov. NeurIPS 2022. https://arxiv.org/abs/2204.03276
- *Contribution:* Shows that PonderNet's sampled exit criterion gives high variance in exit indices. Proposes a deterministic Q-exit criterion and revised parameterisation.
- *Relevance:* A practical fix to apply if we use a PonderNet-style halting head: use a deterministic exit at inference.
- *Overlap:* Medium-high (implementation detail of learned halting).

**[156] Confident Adaptive Language Modeling (CALM).** Schuster, Fisch, Gupta, Dehghani, Bahri, Tran, Tay, Metzler. NeurIPS 2022. https://arxiv.org/abs/2207.07061
- *Contribution:* Per-token early exit in AR decoding. Compares confidence measures (softmax margin, state saturation, a learned classifier) and **calibrates exit thresholds with a statistical guarantee** on sequence-level quality.
- *Relevance:* **Two lessons for our stopping.** (i) Compare a learned exit classifier against softmax and state-change heuristics. (ii) Choose the threshold by calibration on held-out data with a stated tolerance, not by eye.
- *Overlap:* High (methodology for learned stopping).

**[157] Stopping Computation for Converged Tokens in Masked Diffusion-LM Decoding (SureLock).** Oba, Bollegala, Kaneko, Okazaki. ICLR 2026 (per arXiv comment). https://arxiv.org/abs/2602.06412
- *Contribution:* Locks positions whose posterior has stabilised across steps, skipping their query and FFN compute while caching their K/V.
- *Relevance:* A heuristic per-token stopping rule that also saves compute (relevant on CPU). A baseline for learned per-position halting.
- *Overlap:* High (heuristic).

**[158] ALoDLM: Adaptively Looped Diffusion Language Models.** Fang, Li, Kim, Zhao, Koner, Wu, Xu, Chen, Xu, Zhang, Zablocki, Sankaran, Xing. arXiv 2026. https://arxiv.org/abs/2610.04198 ; project page https://alo-dlm.github.io/
- *Contribution:* Within each denoising step, a recurrent core runs up to K=4 passes. A trained exit gate gives per-pass halting probabilities that accumulate (ACT-style), and positions below an entropy threshold are committed.
- *Relevance:* **The closest instance found of trained (ACT/PonderNet-style) halting inside a masked-diffusion LM.** It halts the *inner latent loop* per position, not the number of outer refinement iterations.
- *Overlap:* Medium-high. It narrows §7's "trained halting head appears thinly explored" claim. A learned head that halts *outer* NAR refinement iterations (sequence-level) still appears unreported in NAT.

### 9.5 Cross-layer communication feeding a NAR decoder (brief)

**[159] Understanding and Improving Encoder Layer Fusion in Sequence-to-Sequence Learning (EncoderFusion / SurfaceFusion).** Liu, Wang, Wong, Ding, Chao, Tu. ICLR 2021. https://arxiv.org/abs/2012.14768
- *Contribution:* Analyses why fusing all encoder layers into the decoder (EncoderFusion) helps. Finds the embedding layer matters most and proposes SurfaceFusion (fuse the encoder embedding into the softmax layer). Evaluated on AR MT, summarisation and GEC.
- *Relevance:* **The closest prior work for a learned aggregation of encoder layers feeding the decoder**, together with Dou 2018 [77], Bapna 2018 [78] and DLCL [80]. All are AR.
- *Overlap:* High for the mechanism; untested in NAR.

**[160] Non-Autoregressive Translation with Layer-Wise Prediction and Deep Supervision (DSLP).** Huang, Zhou, Zaïane, Mou, Li. arXiv 2021 (venue unverified in this session). https://arxiv.org/abs/2110.07515
- *Contribution:* NAT with deep supervision and layer-wise predictions fed forward through the *decoder* stack.
- *Relevance:* Cross-depth information flow evaluated in NAT, but on the decoder side, not as encoder-layer aggregation.
- *Overlap:* Medium.

*Verdict for 9.5:* I found no paper that evaluates learned cross-depth *encoder* aggregation (EncoderFusion, DLCL, MUDDFormer-style) specifically in NAR/NAT. The closest NAR evidence is indirect: Kasai et al. [25] (deep encoders matter more for NAR) and DSLP [160] (decoder-side). §7's "does A2 help NAR more than AR?" remains open. As the Stage 0 review notes, testing it needs an AR + A2 arm.

### 9.6 Multi-branch decoders on a shared canvas in NAR (brief)

**[161] Orthros: Non-autoregressive End-to-end Speech Translation with Dual-decoder.** Inaguma, Higuchi, Duh, Kawahara, Watanabe. ICASSP 2021. https://arxiv.org/abs/2010.13047
- *Contribution:* NAR (CMLM) and AR decoders share one speech encoder. The AR decoder rescores the NAR decoder's length-beam candidates.
- *Relevance:* A multi-decoder NAR system on a shared encoder. The decoders are heterogeneous and combined by rescoring, not by sharing a canvas or by disagreement.
- *Overlap:* Medium.

*Verdict for 9.6:* Multi-decoder NAR on a shared encoder exists (Orthros [161], weak-AR auxiliaries [32], mixture decoders [97]). Shared-canvas multi-view consistency exists as training regularisation (MvSR [134]). Multi-hypothesis in one decoder exists (DA-Transformer [12]). Ensembles of masked-diffusion LMs exist (TIE [147]). I found **no NAR seq2seq model with K jointly trained *peer* branches predicting the same masked canvas at each refinement step.** As a mechanism it is a shared-trunk multi-head ensemble (TreeNet [111]) applied to a CMLM decoder, i.e. a combination.

### 9.7 Updated novelty verdicts and methodological lessons

**Novelty verdict per CEPR-Net component** (these supersede §7):

| # | Component | Verdict | Closest prior work |
|---|---|---|---|
| 1 | Serial Transformer encoder | **Not novel.** A standard design choice; deep-encoder/shallow-decoder is the established rationale. | [1], [25], [89], [90] |
| 2 | Cross-encoder / cross-depth communication | **Not novel as a mechanism.** The *NAR-specific evaluation* (does it help NAR more than AR?) appears unreported and is a modest, testable analysis claim. It needs an AR + A2 arm. | [77], [78], [80], [83]–[85], [159]; NAR-side [25], [160] |
| 3 | Parallel branches on a shared NAR canvas | **Not novel as a mechanism** (a shared-trunk multi-head ensemble applied to a CMLM decoder). The specific configuration (K peer NAR branches re-predicting one masked canvas each iteration) was not found, but it is a combination. Its value depends entirely on whether it yields a useful disagreement signal (component 4) or better quality at equal compute. | [111], [113], [114], [32], [97], [134], [147], [161] |
| 4 | Disagreement-guided iterative refinement | **Partially novel, narrowly.** The score (BALD/JSD) is textbook [103, 108, 109]. "Divergence between predictors → re-mask" exists for drafter–verifier pairs [144], AR agreement gating [140], and perturbation/temporal instability [141, 142]. Learned error heads for re-masking are well established [27, 61, 135, 138, 139], and learned halting exists in dLLMs [158]. **Not found:** using *peer-branch epistemic disagreement* in a NAR seq2seq model as the re-mask signal, evaluated against confidence, entropy, MC-dropout, temporal instability and a learned head at matched compute. Frame it as an empirical comparison of uncertainty signals for NAR refinement. | [144], [141], [142], [140], [72], [135], [138], [139], [109], [103] |

The sequence-level learned halting of *outer* refinement iterations in NAT still appears unreported. ALoDLM [158] halts inner loops, and CALM [156] gives the calibration methodology. Treat it as a secondary, small contribution.

**Methodological lessons from the uncertainty literature** (in priority order):

- **L1. Evaluate the signal as an error detector before using it for control.** At every iteration, on the model's *own* drafts (not teacher-forced masks; [126]), label each canvas position correct or incorrect against the reference. Report **AUROC and AUPRC** of each score versus token error. AUPRC matters because errors are the minority class, as in word-level QE [121], where MCC is also standard. Add **rejection/selective-prediction curves**: error rate among the positions kept after re-masking the top-x% most uncertain, swept over x, together with area-under-curve or prediction-rejection ratio [109, 118, 150].
- **L2. Then evaluate it as a controller, at matched compute.** Compare final quality (BLEU, repetition rate) on the quality–compute frontier at **matched decoder-branch passes (NFE)** [146]. K branches cost K× per iteration, so a single-decoder baseline must get K× iterations or K MC-dropout passes. Also report the **change rate** (share of re-masked positions whose token changes) and the **fix rate** (share of re-masked incorrect positions that become correct). [145, 151, 152] show that re-masking often reproduces the same token, which would void any detection gain.
- **L3. Expect and measure shared-trunk collapse.** Shared-trunk heads converge to correlated predictions, and disagreement becomes uninformative [111, 116, 117, 120]. Training all branches on the same KD targets, or adding branch-consistency losses (MvSR-style [134]), makes this worse. Log mean pairwise JSD between branches over training and per iteration. Use diversity levers that do not fake disagreement: independent masks or corruptions per branch (MIMO-style independence [114]), different initialisations, possibly bootstrapped data. Avoid MCL-style specialisation [112], which makes disagreement structural rather than epistemic.
- **L4. Use the right baselines.** At minimum:
  - (a) single-model confidence (Mask-Predict [4]) and threshold re-masking [131];
  - (b) predictive entropy and top-2 margin [63, 137];
  - (c) temperature-scaled confidence [119];
  - (d) **MC-dropout MI** from one decoder at equal passes [104, 123];
  - (e) temporal instability, i.e. KL between consecutive iterations [142], which is free;
  - (f) a learned error head alone [129, 135, 138, 139];
  - (g) the K-branch total entropy H(p̄) versus the JSD alone versus the head + JSD.

  If (d) or (e) matches the JSD, the branches add nothing to component 4. Include an **independent (non-shared) ensemble** as an upper bound [106].
- **L5. Separate aleatoric from epistemic, and test that the separation matters.** Report the total H(p̄), the expected entropy mean H(p_k) and the JSD separately [107, 108]. Then test whether JSD-guided re-masking avoids churning on legitimately ambiguous positions (high mean H(p_k), low JSD) relative to entropy-guided re-masking. Do not assume the JSD is purely epistemic [110].
- **L6. Calibrate thresholds and stopping on held-out data with a stated tolerance** (CALM [156]). Report calibration (ECE, reliability diagrams [119]) for confidence-type scores and for the error head. Use a deterministic exit for PonderNet-style halting [155]. A learned stop counts only if it beats convergence [3], confidence thresholds [70] and stability locking [157] on the latency–quality frontier.
- **L7. Train refinement on the model's own errors** (SMART [5], SCOPE [152]). Otherwise the re-predictor reproduces its own mistakes ("preservation bias"), and no selection signal can help.
- **L8. Seeds and significance.** Uncertainty-quality differences between scores are often small. Report AUROC with bootstrap CIs over sentences, and compare scores on the same positions with paired tests.

---

## Tally of verified papers

Numbered entries [1]–[100] are one paper each. Entry [101] groups 8 papers (PAIR, Progressive Generation, Plan-then-Generate, POINTER, Skeleton-of-Thought, Blockwise Parallel Decoding, Medusa, Pipelined Decoder). Other papers cited inline are GShard, Mixture-of-Agents, BERTScore and sacreBLEU. **Total distinct papers: 100 + 8 + 4 = 112**, all with verified URLs. Venues marked "unverified" are flagged where the venue was not confirmed in this session. The Pipelined Decoder (2506.23431) URL was confirmed by web search only.

*Revision (2026-12-30, after the Stage 0 review):*
- Section 9 adds entries [102]–[161], 60 papers, all with arXiv metadata or proceedings pages checked in this session. QBC [102] was confirmed via mlanthology/HUJI listings, not the ACM page. WMT20 QE [121] was confirmed on the ACL Anthology.
- Press & Wolf (EACL 2017, arXiv 1608.05859) is cited inline in the A6 note.
- **New total: 112 + 60 + 1 = 173 distinct papers.**
- Corrections applied:
  - [24]: venue now verified.
  - [70]: full author list from v4; the v1/v4 author difference explained.
  - [71]: INLG 2026 venue added.
  - [99]: cited at v3, with the earlier titles recorded.
  - A6 note reconciled with ARCH.
  - Failure mode 1 now linked to ARCH Config 1.
  - §7 points to the §9.7 verdicts.
