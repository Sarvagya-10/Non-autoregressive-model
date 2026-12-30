# CEPR-Net: Mathematical Architecture (v0.2.1)

**Status:** revision of draft v0.1 per `docs/reviews/stage0_review.md` and the binding decisions in `docs/stage1_decisions.md` (D1–D8). Nothing here has been run. Every number is an analytic count or a design target, not an empirical result. Throughput figures marked "est." are FLOP-scaled from the one measurement we have (`experiments/reports/cpu_benchmark.json`) and must be replaced by the Stage 4 measurement (D6).

**Working name:** CEPR-Net. It is a label only, and no novelty is claimed from it or for any single component (`docs/research_vision.md`).

**Scope (D1):** a text-to-text **non-autoregressive** encoder–decoder with four components:
1. a serial pre-LN encoder $\mathcal E_1\to\dots\to\mathcal E_n$;
2. one cross-encoder (cross-depth) communication mechanism;
3. $K$ parallel decoder branches that read the same encoder memory and write to one shared output canvas;
4. **disagreement-guided iterative refinement** (the centre of this document, §6).

There is **no autoregressive step anywhere** in CEPR-Net, Vanilla NAT or Mask-Predict: not at inference, not as a re-scorer, not as a length decider. AR appears only as a separate baseline (D3). Sequence-level distillation is optional and data-side only (D7).

---

## Change log (v0.1 → v0.2)

| Finding (review) | What changed in v0.2 |
|---|---|
| D1 scope | Doc refocused on the four components. Hierarchical / iterative / hybrid decoders moved to a compact §11 "Stage 7 configurations" with equations and matching. Branch B/C reduced to one future-work paragraph (§15). |
| **M4** parameter targets and matching rule conflict | Single rule from D2 adopted everywhere: total trainable params within ±3% of the reference, tied embeddings counted once, matched **only by FFN width** (encoder FFN for encoder-side ablations, decoder FFN for decoder-side). FFN width is changed only when a model would otherwise fall outside ±3%, and then set to minimise \|Δ\|. All counts recomputed by building `torch.nn` modules (§8). The v0.1 "widened control" rule is dropped; variants pay for added parameters by shrinking their own FFN. |
| D5 / planned vocabulary | Every count recomputed at **V = 4096** (joint BPE), $S_{\max}=T_{\max}=64$. |
| **m3** idle positional rows / length classes | $S_{\max}=T_{\max}=64$, fixed by D9.3, with a recount rule if it ever changes (−256 per removed position per table, −257 per removed length class). $\hat T$ is clamped to $[1,64]$. |
| **m2** "−24%" for shared Config 3 (should have been −22.1% at $L_{enc}=4$, V=8000) | Percentages now given per model, from the V=4096 recount: shared iterative is **−27.25%** at the recommended reference and is labelled **unmatched** (D2 exception). The other candidate references' values are listed in §8.2. |
| **M7(a)** Configs 2/4 cannot cache the C-memory K/V | §9 and §11: cross K/V over $M$ is cached across passes; the K/V over the canvas-dependent coarse memory $C$ is **recomputed every pass**, and counted. |
| **M7(b)** length beam and AR beam missing from FLOPs | FLOPs are stated as a function of $(I,\ell,\text{beam})$; ℓ=3 and AR beam 4 rows added. |
| **M7(c)** AR needs $T{+}1$ steps | AR FLOPs use $T+1$ steps (EOS). |
| **M5(a,b)** AR without KV cache; beam in main row | AR FLOPs assume an incremental KV cache for self-attention plus cached cross K/V. The main comparison row is greedy; beam 4 is a separate row (D3). |
| **M8** H-tests unbudgeted; novelty claims untested | H1–H12 replaced by the directive's ablations A–H (labels per D9.1 since v0.2.1) plus **H_dis** and **H_div** (§12), each with a controlled comparison, decision rule, priority and seed count. Most are evaluation-only on the same checkpoints. Disagreement-based re-masking (LIT claim 2) is now the central component. A learned stopping head (LIT claim 3) is formalised (§6.5). An optional AR + A2(i) arm addresses LIT claim 1 at the lowest priority. |
| **B1(d)** merge / cut ARCH tests | Training arms beyond the four baselines are reduced to: no-A2, K=1, K∈{3,4}, one diversity arm (conditional), A2(iii) and AR+A2 (optional), listed in priority order so they can be cut from the bottom. |
| **m1** γ redundant with LN gain | γ removed. Scalar-mix init gives 94.8% of the weight to $H_n$ for $n=3$ (93.2% for $n=4$). |
| **m4** special tokens; EOS/SEP/UNK at canvas positions | One list of six specials (`[PAD] [UNK] [BOS] [EOS] [MASK] [SEP]`). At valid canvas positions all six are masked for every NAR model, so no implicit length change is possible. |
| **m5** pseudocode bugs (chained indexing no-op, `.all(-1)`, per-row $n_t$) | §10 rewritten with `scatter_`/`gather`, per-row $n_t$ from each row's $\hat T_b$, and `.all(-1)`. |
| **m6** falsification threshold | Final decisions use the METH criterion: paired bootstrap 95% CI excludes 0 **and** \|Δ\| > 2× seed std (3 seeds). |
| **m7** A2(iii) gate stays closed at init | The A2(iii) follow-up uses a Flamingo-style $\tanh(\alpha_l)$ scalar gate with $\alpha_l=0$: exact identity at init, and $\partial/\partial\alpha_l\neq0$ at step 0, so it can open within the first steps. |
| **m16** token-level fusion mixes modes | Fusion is now the mean of branch probabilities (§4.3). Per-branch vs fused repetition rate and per-branch single-branch decodes are mandatory diagnostics (§4.5). |
| Missed: target conventions | §5.1: NAR targets are stored without `[EOS]`; AR uses `[BOS]` input and `[EOS]` target; the length head target is the EOS-free length. |
| Missed: length beam vs $T_{\max}$ | §5.2: candidate lengths clamped to $[1,T_{\max}]$. |
| Missed: non-communicating ensemble baseline | §4.4 states exactly what the branches share and do not share; K=1 and the per-branch single decodes serve as the no-ensemble and no-fusion controls. |
| D4 disagreement measures and validation | §6.1 and §6.8. Token error defined on **gold-length (oracle-length) canvases** (§5.3). |
| D6 throughput | Reference choice (§8.1) weighs the measured ~800 tok/s; the smaller reference is ~1.4× faster per token (est.). |
| **v0.2.1 (D9 reconciliation)** | (1) §12 relabelled to the directive's A–H per D9.1 (A/B cross-encoder; C K=1 vs K=2; D/E refinement off/on, with the policy comparison as a sub-study of E; F threshold stopping; G learned stop head; H branch count with K=3 = 3×1, decoder $d_{ff}$ 1367), plus H_dis and H_div. A2(iii) and AR+A2 are supplementary rows. (2) $S_{\max}=T_{\max}=64$ confirmed: every count in §8 and §16 was computed with 64-row positional tables and a 64-class length head (D9.3). (3) §7.1 is the single canonical loss definition, with per-branch terms, weights and per-model variants. §6.5 is the single stop-variant registry (S-fix, S0a/b, S1–S4; post hoc only, never joint). (4) D9.5 split rule stated in §6.6 and the registry. (5) New §16 "Interfaces for methodology". |
| Coordinator: literature findings (LIT §9) | §6.0 positions component 4 against DualDiffusion [144], CORE [141], stability-weighted decoding [142], Token-Critic [135], RemeDi [138] and PRISM [139], and names JSD as the textbook BALD score. Cheap inference-only controls added (entropy, margin, inter-iteration flip). MC-dropout and an independent ensemble are added as optional, costed controls (§6.4). Controller diagnostics at matched passes (change rate; wrong→right vs right→wrong) in §6.8. JSD between branches logged during training, with a warning about collapse-inducing losses (§6.7). Total = aleatoric + epistemic reported separately, with an ambiguity-churn check (§6.8). |
| Not resolved here (flagged) | (1) Resolved in v0.2.1: §12 uses the D9.1 labels. (2) The 60 CPU-hour costing of the run list belongs to METH v1.1. (3) M10: per D9.6, GLAT/CTC is a reserve row and AR 6+1 is a 1-seed supplementary row (counted in §8.3 and §16). |

---

## 0. Architecture diagram

```
SOURCE X (B x S)
   |  E[X] + P_src
   v
 H_0 -> [E_1] -> H_1 -> [E_2] -> H_2 -> [E_3] -> H_3        C1 serial pre-LN encoder
   \________\__________\_______________/                     C2 A2(i): x_l = sum_{k<l} a_{l,k} H_k
                    |                                            M  = LN( sum_l softmax(s)_l H_l )
                    M  (B,S,d) ----------------------------+
                    | masked mean                          | cross K/V per decoder block,
                    v                                      | computed ONCE, reused by all I passes
     length head -> T_hat (clamped)                        |
                    |                                      |
   shared canvas Y^(t) (B x T_hat), Z = E[Y] + P_tgt       |
          |                     |                          |
     [D^1: 2 blocks]       [D^2: 2 blocks]   ... D^K       C3 parallel branches (no gate)
          |                     |
       p_1(.|i)              p_2(.|i)                         tied head per branch, restricted vocab
          \_________ p_bar = mean_k p_k _________/
                    |            |
        y_i = argmax p_bar   scores: d_i = H(p_bar) - mean_k H(p_k)   (JSD, primary)
                    |                c_i = max p_bar                  (confidence control)
                    v
     C4 refinement, pass t = 1..I-1:  select n_t positions by policy (a)-(e),
        re-mask them on the SHARED canvas, re-run ALL branches, overwrite only those
        positions; stop by fixed I, threshold (f) or learned stop head (g)
                    v
               OUTPUT Y_hat (strip batch padding)
```

---

## 1. Notation

| Symbol | Meaning | Reference value |
|---|---|---|
| $S, T$ | source length; gold target length (EOS-free) | ≤ $S_{\max}=T_{\max}=64$ BPE tokens (D9.3: training pairs with a longer target are dropped from training only; eval references are never dropped) |
| $\hat T$ | predicted canvas length | $\in[1,T_{\max}]$ |
| $d,\ h,\ d_h$ | width, heads, head width | 256, 4, 64 |
| $d_{ff}$ | FFN inner width (encoder and decoder) | 768 (recommended reference, §8.1) |
| $V$ | joint BPE vocabulary incl. 6 specials | 4096 |
| $\mathcal V^\circ$ | output vocabulary at canvas positions = $V\setminus\{$PAD, UNK, BOS, EOS, MASK, SEP$\}$ | 4090 |
| $n$ ($=L_{enc}$) | encoder blocks | 3 |
| $K,\ L_b$ | branches; blocks per branch | 2, 2 |
| $I$ | number of decoder passes ($I=1$ is pure NAR) | 1, 2, 4, 8 |
| $\ell$ | length-beam width | 1 (3 as a reported variant) |
| $E\in\mathbb R^{V\times d}$ | shared embedding = tied output weight | |
| $H_l$ | encoder residual stream after block $l$ ($H_0$ = embeddings) | |
| $M$ | encoder memory | |
| $Y^{(t)}$ | shared canvas after pass $t=0..I-1$ | |
| $\mathcal M^{(t)}$ | positions re-predicted at pass $t$ ($\mathcal M^{(0)}$ = all) | |
| $p_k^{(t)}(\cdot\mid i)$ | branch-$k$ distribution at position $i$, pass $t$, over $\mathcal V^\circ$ | |
| $\bar p_i$ | $\frac1K\sum_k p_k(\cdot\mid i)$ | |
| $A$ | decoder-block evaluations per sentence $=I\cdot K\cdot L_b$ (D2) | |
| $H(\cdot)$ | Shannon entropy in nats | |

---

## 2. Component 1: serial encoder

$$H_0=\mathrm{Dropout}(E[X]+P^{src}_{0:S}),$$
$$u_l=x_l+\mathrm{MHA}(\mathrm{LN}^a_l(x_l),\mathrm{LN}^a_l(x_l),\text{pad}_X),\qquad H_l=u_l+\mathrm{FFN}_l(\mathrm{LN}^f_l(u_l)),$$
with $\mathrm{FFN}(z)=W^{(2)}\mathrm{GELU}(W^{(1)}z+b^{(1)})+b^{(2)}$, $W^{(1)}\in\mathbb R^{d_{ff}\times d}$. The block input is $x_1=H_0$, and $x_l=H_{l-1}$ on the plain path or the A2(i) mix (§3). The depth index $l$ is the "hierarchy": $H_1..H_n$ are successive abstraction levels of the same source.

---

## 3. Component 2: cross-encoder communication

### 3.1 Chosen mechanism for the first implementation: A2(i) learned depth aggregation

Two parts, both identity-initialised:

1. **DLCL-style input aggregation** for $l\ge2$:
$$x_l=\sum_{k=0}^{l-1}a_{l,k}H_k,\qquad a_{l,k}\in\mathbb R,\quad a_{l,k}\big|_{init}=\mathbb 1[k=l-1].$$
2. **Memory scalar mix:**
$$M=\mathrm{LN}_{enc}\Big(\sum_{l=0}^{n}\alpha_lH_l\Big),\qquad\alpha=\mathrm{softmax}(s),\quad s\big|_{init}=(0,\dots,0,4).$$
At init, $x_l=H_{l-1}$ exactly, and $\alpha_n=e^4/(n+e^4)=0.948$ for $n=3$. (γ of v0.1 is removed: it is an exact reparameterisation of the $\mathrm{LN}_{enc}$ gain, m1.)

Parameters: $(n+1)+\big(\tfrac{n(n+1)}2-1\big)=$ **9** for $n=3$ (14 for $n=4$). FLOPs: $2Sd\,(\sum_{l=2}^n l+n+1)$, which is about 0.15 MFLOP per sentence.

**Why this one.**
- It is the cheapest mechanism with an exact identity init. It adds 9 parameters, so the no-cross-encoder ablation is matched with no FFN change at all, and nothing else in the model moves.
- It is numerically safe and needs no new attention, which matters when every run costs hours.
- It is the floor that any richer mechanism has to beat.

**Is it "communication"? An honest answer.** A2(i) is a learned, **input-independent** weighted sum over depths. It gives every later block and the decoder a direct linear path to every earlier depth (dense connectivity), so information *does* cross depths without passing through the intermediate blocks. But the routing is the same for every token and every sentence: no layer *queries* another. It therefore tests **cross-depth aggregation**, the weakest form of cross-depth communication. A positive result supports "direct access to earlier depths helps NAR". A null result does **not** refute content-dependent cross-depth communication. The hypothesis is worded accordingly (A / B, §12).

### 3.2 Planned follow-up: gated cross-layer attention, A2(iii)

This is the content-dependent mechanism, compared against A2(i) once the reference exists (supplementary B′, §12). After each block $l=1..n$:
$$\mathcal K_l=[H_0+\delta_0;\ \dots;\ H_{l-1}+\delta_{l-1}]\in\mathbb R^{B\times lS\times d},$$
$$\tilde H_l=H_l+\tanh(\alpha_l)\cdot\mathrm{MHA}^g\big(\mathrm{LN}^q(H_l),\ \mathrm{LN}^{kv}(\mathcal K_l),\ \text{pad}\big),\qquad\alpha_l\big|_{init}=0.$$
- $\tilde H_l$ replaces $H_l$ as the next block's input. The memory is $M=\mathrm{LN}_{enc}(\tilde H_n)$; there is no scalar mix, so one mechanism is compared at a time.
- $\mathrm{MHA}^g$, $\mathrm{LN}^q$ and $\mathrm{LN}^{kv}$ are shared across layers; $\delta_j\in\mathbb R^d$ are depth embeddings.
- At init it is the exact identity. The gradient with respect to $\alpha_l$ is non-zero at step 0, which fixes m7.
- Params: $4d^2+4d+4d+nd+n=$ **264,963** ($n=3$). FLOPs: $O(S\cdot lS\cdot d)$ per layer.
- Matching (D2, encoder side): the A2(iii) model shrinks its **encoder** FFN from 768 to **596** (count 6,767,423, +0.004%). Unmatched, it would be +3.92%, outside the band.
- The per-position variant A2(ii) of v0.1 is dropped from the plan (future work).

### 3.3 Ablation A (no cross-encoder; B is the reference)

This is the same model with $x_l=H_{l-1}$ and $M=\mathrm{LN}_{enc}(H_n)$. Count: 6,767,168 (−9 parameters, −0.0001%). No FFN change is needed: one encoder-FFN unit is $3\times513=1{,}539$ parameters, far larger than the 9-parameter gap and far inside ±3%.

---

## 4. Component 3: parallel decoder branches on a shared canvas

### 4.1 Decoder block (shared by every NAR model)
$$z\leftarrow z+\mathrm{MHA}^{self}(\mathrm{LN}(z),\mathrm{LN}(z),\text{canvas pad})\quad(\text{bidirectional, no causal mask})$$
$$z\leftarrow z+\mathrm{MHA}^{cross}(\mathrm{LN}(z),M,\text{src pad}),\qquad z\leftarrow z+\mathrm{FFN}(\mathrm{LN}(z)).$$

### 4.2 Branches
The canvas embedding is $Z=\mathrm{Dropout}(E[Y]+P^{tgt}_{0:\hat T})$. Branch $k$ is $L_b$ blocks plus its own final LN:
$$\bar H^k=\mathrm{LN}_k\big(D^k(Z,M)\big),\qquad \ell^k_i=\bar H^k_iE^\top+b_{out},\qquad p_k(v\mid i)=\frac{\exp\ell^k_{i,v}\,\mathbb 1[v\in\mathcal V^\circ]}{\sum_{u\in\mathcal V^\circ}\exp\ell^k_{i,u}}.$$
- The head weight $E$ and the bias $b_{out}$ are shared by all branches. Each branch has its own LN.
- Every branch reads the **same** $Z$ (the shared canvas) and the same $M$. Each branch has its own cross-attention projections, so there are $K L_b$ cached K/V pairs.

### 4.3 Fusion: mean of probabilities (decision)
$$\bar p_i=\frac1K\sum_{k=1}^K p_k(\cdot\mid i),\qquad \hat y_i=\arg\max_{v\in\mathcal V^\circ}\bar p_i(v),\qquad c_i=\max_v\bar p_i(v).$$
Why the mean and not a learned gate:
1. **One object for prediction, confidence and disagreement.** With uniform weights, $H(\bar p)=\frac1K\sum_kH(p_k)+\mathrm{JSD}$ holds exactly for the *same* $\bar p$ that produces the prediction and the confidence control. Disagreement and confidence are then two decompositions of one quantity, which makes "does $d$ add to $c$?" a clean question.
2. A learned gate could route each position to its most confident branch. That makes the fused confidence absorb the disagreement and confounds the d-vs-confidence comparison.
3. No parameters, so no gate collapse, which was failure F3 of v0.1.
4. With per-branch losses (§7), each $p_k$ is a trained predictor, and the probability mean is the standard ensemble combiner.

The **learned gate** is kept only as a Stage-7 variant (§11.4). If it is used, the prediction and the confidence control use the gated mixture, while disagreement stays as defined in D4 on the uniform $\bar p$.

Cost: $K$ head projections per predicted row instead of 1. At V=4096 and $d=256$ that is $2dV=2.10$ MFLOP per row per branch (§9).

### 4.4 What the branches share and do not share
- **Share:** encoder, memory, canvas embedding, positional tables, output head, and the canvas content between passes (the fused argmax is written to one canvas that every branch conditions on).
- **Do not share:** decoder block weights and the final LN.
- **Within a pass the branches do not communicate.** Their only interaction is through the shared encoder during training (summed gradients) and through the shared canvas across refinement passes.
- So CEPR-Net at $I=1$ is a shared-encoder ensemble of $K$ shallow decoders. The K=1×4 model (ablation C) is the matched non-ensemble control, and decoding each branch alone (argmax $p_k$) is the no-fusion control, which costs nothing.

### 4.5 Branch diagnostics (reported for every multi-branch model)
These are computed on valid predicted positions at pass 0 and at a mid pass.
- Linear CKA between $\bar H^k$ and $\bar H^{k'}$. The seed-null is the CKA between branch 1 of seed $s$ and branch 1 of seed $s'$, which is free from the 3 reference seeds.
- Per-branch accuracy $\mathrm{acc}_k$, fused accuracy, and oracle accuracy $\frac1N\sum\mathbb 1[\exists k:\hat y^k_i=y_i]$.
- Pairwise argmax agreement $\mathrm{agree}_{kk'}$, overall and conditioned on a fused error.
- **Mode mixing (m16):** repeated-token and repeated-bigram rate of each single-branch decode vs the fused decode, and quality of each single-branch decode vs fused. If the fused output repeats more than each branch, token-level fusion is mixing modes.

---

## 5. Canvas, length and the definition of token error

### 5.1 Specials and targets
- There are six specials: `[PAD] [UNK] [BOS] [EOS] [MASK] [SEP]`.
- NAR targets are stored **without** `[EOS]`. $T$ is the EOS-free length, and it is the length-head target.
- AR uses `[BOS]` as its first input and `[EOS]` as its final target, so it takes $T+1$ steps.
- At valid canvas positions, every NAR model restricts the output to $\mathcal V^\circ$. No special token can be emitted, so no implicit length change can occur (m4).

### 5.2 Length predictor
$$\bar m=\frac{\sum_s\mathbb 1[x_s\neq\text{PAD}]M_s}{\sum_s\mathbb 1[x_s\neq\text{PAD}]},\qquad p(T{=}j\mid X)=\mathrm{softmax}(W_{len}\bar m+b_{len})_j,\ j=1..T_{\max}.$$
- Inference uses $\hat T=\arg\max_j$, clamped to $[1,T_{\max}]=[1,64]$. With length beam ℓ, the top-ℓ lengths are each clamped, each decoded as its own canvas, and the candidate with the highest mean $\log c$ is selected (the CMLM rule).
- Length is fixed before any branch runs, so all branches share one position-aligned canvas and refinement never changes length.

### 5.3 Token error: definition (fixes the length interaction)
With $\hat T\neq T$, "the token at position $i$ is wrong" is ill-defined. The three options considered:
- (a) Restrict to sentences with $\hat T=T$. This conditions on length-prediction success, which selects easier sentences and biases every AUROC.
- (b) Align $\hat Y$ to $Y$ by edit distance. The labels then depend on alignment tie-breaking, and a single insertion turns all later tokens into "shift errors" that no position-wise signal can predict.
- (c) **Oracle-length canvases (chosen).** For signal validation and for training the learned heads, the canvas is built with the gold length $T$, and the full refinement procedure is run on it unchanged. The token error is
$$z_i^{(t)}=\mathbb 1\big[\hat y_i^{(t)}\neq y_i\big],\qquad i=0..T-1.$$

Option (c) is length-correct by construction, uses every sentence, and isolates token errors from length errors, which are reported separately (length accuracy and the $|\hat T-T|$ histogram). Option (a) is reported as a robustness check: the AUROCs recomputed on the $\hat T=T$ subset of predicted-length decoding.

**Gold $T$ never enters a reported generation-quality metric.** Quality, latency and passes are always measured with $\hat T$.

---

## 6. Component 4: disagreement-guided iterative refinement

### 6.0 Relation to prior work (citations per `literature_review.md` §9)
- The generalised JSD is the **BALD** mutual-information score (Houlsby et al. 2011), with the branches standing in for posterior samples. This is textbook, and we do not present it as a new score.
- **Closest re-masking work:**
  - DualDiffusion [144] re-masks where a drafter and a verifier disagree.
  - CORE [141] re-masks tokens that are unstable under context perturbation.
  - Stability-weighted decoding [142] uses change between iterations.
  - Token-Critic [135], RemeDi [138] and PRISM [139] train learned re-masking or quality heads. Our error head (§6.6) belongs to this family, but it is a tiny post-hoc head on detached signals, not a separate critic network or a fine-tuning stage.
- The literature review found no prior work that uses disagreement among **K jointly trained peer branches** sharing one encoder and one canvas. That is a gap to test, not a claimed contribution, and §6.7 explains why it may fail.

### 6.1 Per-position signals (D4)
All signals are computed from the restricted branch distributions of the pass at which position $i$ was last predicted:

| Signal | Definition | Range |
|---|---|---|
| **Generalised JSD (primary)** | $d_i=H(\bar p_i)-\frac1K\sum_kH(p_k(\cdot\mid i))=\frac1K\sum_k\mathrm{KL}\big(p_k(\cdot\mid i)\,\|\,\bar p_i\big)$ | $[0,\log K]$ |
| Argmax disagreement | $d^{arg}_i=\binom K2^{-1}\sum_{k<k'}\mathbb 1[\arg\max p_k\neq\arg\max p_{k'}]$ | $[0,1]$ |
| Total entropy | $u_i=H(\bar p_i)$ | $[0,\log\lvert\mathcal V^\circ\rvert]$ |
| Aleatoric part (diagnostic) | $a_i=\frac1K\sum_kH(p_k)$, so $u_i=a_i+d_i$ | |
| Confidence control | $\kappa_i=1-c_i=1-\max_v\bar p_i(v)$ | $[0,1)$ |

- $d_i$ is the mutual information between the predicted token and the branch index under a uniform prior on branches: the "epistemic" term of the total-uncertainty decomposition.
- To second order in $p_k-\bar p$, $d_i\approx\frac1{2K}\sum_k\sum_v\frac{(p_k(v)-\bar p(v))^2}{\bar p(v)}$, i.e. a $\chi^2$-weighted **between-branch variance** of the predictions.
- For $K=2$, Pinsker gives $d_i\ge\frac14\mathrm{TV}(p_1,p_2)^2$.

**Stale vs fresh scores.** A position that is visible in the canvas sees its own token as input, so re-scoring it would give $c\approx1$ and $d\approx0$ trivially. As in Mask-Predict, each position therefore keeps the scores from the last pass at which it was predicted (masked). After pass 0 every score is fresh. Scores are recomputed only for $\mathcal M^{(t)}$, which is also why the head is evaluated on masked rows only (§9). Each position's **age** $t-t_i$ (passes since it was last predicted) is tracked.

### 6.2 What "refining a position" means
Given $Y^{(t-1)}$, the stored scores, and a selected set $\mathcal M^{(t)}$:
1. **Re-mask:** set $\tilde Y_j=\texttt{[MASK]}$ for $j\in\mathcal M^{(t)}$, and $\tilde Y_j=Y^{(t-1)}_j$ otherwise.
2. **Re-predict through all branches:** run every branch $D^1..D^K$ on $Z=E[\tilde Y]+P^{tgt}$ with the cached memory K/V, and compute $p_k^{(t)}$ and $\bar p^{(t)}$ at $j\in\mathcal M^{(t)}$.
3. **Overwrite only the selected positions:** $Y^{(t)}_j=\arg\max\bar p^{(t)}_j$ and fresh scores for $j\in\mathcal M^{(t)}$. All other tokens and their stored scores stay fixed.

A position can be re-predicted to the same token; it still counts as refined.

### 6.3 Count schedule (shared by policies a–e)
Mask-Predict linear decay: $n_0=\hat T$ (pass 0 predicts everything), and for $t=1..I-1$
$$n_t=\Big\lfloor\hat T\,\frac{I-t}{I}\Big\rfloor,$$
computed **per row** from that row's $\hat T_b$. If $n_t=0$ the row stops. Total predicted rows: $R(I,\hat T)=\hat T+\sum_{t=1}^{I-1}n_t\approx\hat T\frac{I+1}2$. Under adaptive stopping (§6.5), $n_t$ uses $I_{\max}$.

### 6.4 Selection policies
Each policy returns $\mathcal M^{(t)}$ with $|\mathcal M^{(t)}|=n_t$. **Ties** are broken by lower $c_i$, then by lower index (deterministic).

| Policy | $\mathcal M^{(t)}$ | Role |
|---|---|---|
| (a) **Random** | uniform random $n_t$-subset of $\{0..\hat T-1\}$; RNG seeded by (sentence id, $t$) | control: does *any* score matter? |
| (b) **Confidence** | $\mathrm{argtop}_{n_t}\,\kappa_i$ (lowest $c_i$) | Mask-Predict; the control signal of D4 |
| (c) **Disagreement** | $\mathrm{argtop}_{n_t}\,d_i$ (highest JSD) | the tested signal |
| (d) **Combined** | $\mathrm{argtop}_{n_t}\,s_i$, $s_i=w\,\rho_i(d)+(1-w)\,\rho_i(\kappa)$ | complementarity |
| (e) **Learned** | $\mathrm{argtop}_{n_t}\,e_i$ with $e_i$ from the error head (§6.6) | learned selection |
| (b-ent) Entropy control | $\mathrm{argtop}_{n_t}\,u_i=H(\bar p_i)$ | total uncertainty, no training |
| (b-mar) Margin control | $\mathrm{argtop}_{n_t}\,\big(1-(\bar p_i^{(1)}-\bar p_i^{(2)})\big)$, using the top-2 probabilities of $\bar p_i$ | no training |
| (b-flip) Inter-iteration change | $\mathrm{argtop}_{n_t}\,f_i$, where $f_i=\mathbb 1[\text{token at }i\text{ changed the last time it was re-predicted}]$, ties by $\kappa_i$; at $t=1$, $f\equiv0$, so it equals (b) | stability signal, as in [142]; no training |
| (opt) MC-dropout | apply (c) to $K_{mc}=4$ dropout-on passes of the **K=1** model instead of K branches | optional; decoder cost ×4 per pass |
| (opt) Independent ensemble | apply (c) to 2 separately trained Mask-Predict models sharing nothing | optional; +1 training run; 2× params (unmatched) |

- In (d), $\rho_i(\cdot)\in[0,1]$ is the within-sentence normalised rank (rank / $(\hat T-1)$). The primary setting is $w=0.5$, fixed, with no tuning. Rank averaging is used because $d$ and $\kappa$ live on different scales and their distributions shift across passes. A sensitivity check uses $w\in\{0.25,0.75\}$ chosen on val_select only.
- In (c), report the fraction of selections decided by the tie-break. If branches collapse ($d\equiv0$), (c) silently degenerates to (b), and that must be visible.
- The two optional controls separate "disagreement among *jointly trained peer branches*" from cheaper (MC-dropout) and stronger (fully independent members) ways of getting a committee. They run only if budget remains after the E-policy sub-study.
- The policies differ **only** in which positions are chosen. Count, passes, weights and the canvas are identical, so A and FLOPs are equal across (a)–(e) up to the negligible scoring cost.

### 6.5 Stopping
The fixed-$I$ comparisons of (a)–(e) run exactly $I$ passes per row, except where $n_t=0$. Adaptive stopping is evaluated separately, on top of the retained selection policy.

**(f) Threshold stopping.** After pass $t\ge0$, row $b$ stops if
$$\Sigma_b^{(t)}\le\tau,\qquad\Sigma\in\Big\{\max_id_i,\ \tfrac1{\hat T}\textstyle\sum_id_i,\ \max_ie_i\Big\},$$
or if $t=I_{\max}-1$, or if $n_{t+1}=0$. The **no-change rule** ($Y^{(t)}_b=Y^{(t-1)}_b$, $t\ge1$) and the **mean-confidence rule** ($\frac1{\hat T}\sum_ic_i\ge\tau_c$, the v0.1 rule) are the controls.
- $\tau$ is chosen on **val_select** from a grid of 20 quantiles of $\Sigma$. The criterion: minimise mean passes subject to val_select quality ≥ (fixed-$I_{\max}$ quality − δ), with δ fixed in METH (proposed 0.3 BLEU or the task-metric equivalent).
- Finished rows leave the batch, so the saving is real compute.

**(g) Learned stopping head.**
$$q_b^{(t)}=\sigma\big(u^\top\psi_b^{(t)}+u_0\big),$$
$$\psi_b^{(t)}=\Big[\max_id_i,\ \overline{d},\ \max_i\kappa_i,\ \overline{\kappa},\ \max_ie_i,\ \tfrac{\#\text{changed at }t}{\hat T},\ \tfrac{t}{I_{\max}},\ \tfrac{n_{t+1}}{\hat T}\Big].$$
- This is logistic regression on 8 detached sequence-level features, 9 parameters.
- **Target** (on oracle-length trajectories): $y^{stop}_b{}^{(t)}=\mathbb 1\big[E_b^{(t)}\le E_b^{(I_{\max}-1)}\big]$, where $E_b^{(t)}=\sum_iz_{b,i}^{(t)}$ is the token-error count. In words: stopping now loses nothing relative to running every pass.
- **Rule:** stop if $q\ge\tau_q$, with $\tau_q$ chosen on val_select by the same criterion as (f).

**Stop-variant registry.** This table is the single authoritative list (D9.4). Every variant stops at $t=I_{\max}-1=7$ or at $n_{t+1}=0$ in any case.

| ID | Type | Rule | Fitted parameters | Fit mode | Fit / tune / compare | Ablation |
|---|---|---|---|---|---|---|
| S-fix | fixed schedule | exactly $I$ passes, $I\in\{1,2,4,8\}$ | none | — | — / — / val_eval | D/E; baseline of F, G |
| S0a | control | no change: $Y^{(t)}_b=Y^{(t-1)}_b$, $t\ge1$ | none | — | — / — / val_eval | F control |
| S0b | control | mean confidence $\frac1{\hat T}\sum_ic_i\ge\tau_c$ | $\tau_c$ | — | — / val_select / val_eval | F control |
| S1 | adaptive threshold | $\max_id_i\le\tau$ | $\tau$ | — | — / val_select / val_eval | F |
| S2 | adaptive threshold | $\frac1{\hat T}\sum_id_i\le\tau$ | $\tau$ | — | — / val_select / val_eval | F |
| S3 | adaptive threshold | $\max_ie_i\le\tau$ (error head of §6.6) | $\tau$; error head 353 | **post hoc**, decoder frozen | train-split self-generated canvases / val_select / val_eval | F |
| S4 | learned stop head | $q_b^{(t)}\ge\tau_q$ | $u,u_0$ (9); $\tau_q$ | **post hoc**, decoder frozen | train-split self-generated canvases / val_select / val_eval | G |

**Jointly trained stop or error heads (trained inside the main loop) are not used in any arm.** The reasons are in §6.6. No head ever sends gradient into the encoder or the decoder.

### 6.6 The learned error head (policy e, stop feature)
$$e_i=\sigma\big(\mathrm{MLP}(\phi_i)\big),\qquad \mathrm{MLP}:9\to32\to1\ (\text{GELU}),\ \textbf{353 params},$$
$$\phi_i=\mathrm{sg}\Big[d_i,\ d^{arg}_i,\ u_i,\ \kappa_i,\ a_i,\ t-t_i,\ \tfrac{i}{\hat T},\ \tfrac{\hat T}{T_{\max}},\ \tfrac{t}{I_{\max}}\Big].$$
- **Target:** $z_i=\mathbb 1[\hat y_i\neq y_i]$ on oracle-length canvases (§5.3). Loss: BCE.
- **Features** are functions of model outputs only. A hidden-state variant (appending $\mathrm{sg}[\frac1K\sum_k\bar H^k_i]$, +8,192 parameters) is a reported option, not the default: it is more likely to overfit, and it is harder to tell whether it uses disagreement or something else.
- **Training mode (decision): post hoc, decoder frozen.** After the CEPR-Net checkpoint is selected, the real inference procedure is run on a hash-selected 20k-sentence subset of the **training split**, at gold length $T$, with the deployed policy (b) or (c) and $I_{\max}=8$. Every $(\phi_i,z_i)$ at every pass for $i\in\mathcal M^{(t)}$ is recorded. The heads are fit on these self-generated canvases (SMART-style data, but no gradient reaches the decoder). The stop head is fit on the same trajectories.
  - *Why not joint training:* during training, canvases are built from gold context by uniform masking, while the head is used on self-generated canvases containing model errors. Joint training would fit the wrong distribution, and if gradients were not stopped it would push the decoder to make its errors easier to detect.
  - *Train-split bias:* training-split error rates are lower than validation error rates. Selection uses only the within-sentence ranking of $e_i$, which is insensitive to a base-rate shift. Every threshold that depends on calibration ($\tau$ in f, $\tau_q$ in g) is tuned on val_select, and the train-vs-val_select error-rate gap is reported.
- **No reference leakage at inference.** The gold sequence enters only as the training label $z$ and as the canvas length *during head fitting*. At inference the inputs are $\phi$ computed from $\hat T$ and the model's own distributions.
- **Splits (D9.5, binding).** Both the error head and the stop head are **fit on self-generated canvases from the training split**. Their thresholds and hyperparameters (τ, τ_q, MLP width, weight decay, epochs) are **tuned on val_select**. Every comparison involving them is **on val_eval**. Test is used once (D5).

### 6.7 Branch diversity: the critical failure mode

**Why collapse is the default expectation.**
1. Every branch has the same input $(Z,M)$, the same targets and the same loss $\mathcal L_k(\theta_k)=\mathbb E[\mathrm{CE}(y,p_{\theta_k})]$. The population minimiser is the same $p^\star(\cdot\mid\text{context})$ for every $k$. At the optimum, $p_k=p^\star$ for all $k$, so $d\equiv0$.
2. **Symmetry.** If $\theta_1=\theta_2$ at init and the dropout masks coincide, the gradients are identical forever and $\theta_1(t)=\theta_2(t)$. The only symmetry breakers are init and per-branch stochasticity (dropout, masking).
3. **Common-mode errors are invisible to $d$.** Write branch logits as $\ell^k=\ell^{sh}+\delta^k$, where $\ell^{sh}$ is the part induced by the shared encoder and the shared canvas. $d$ depends only on the spread of $\{\delta^k\}$. An error caused upstream, such as an encoder misreading or a wrong neighbouring token on the canvas, moves all branches together and gives $d\approx0$ at an erroneous position, while confidence can still be low. So $d$ can detect only branch-specific (decoder-variance) errors. This is the mechanistic reason why disagreement may *lose* to confidence, and it must be stated with the results.
4. **Where diversity survives.** Away from the optimum (we train for a few epochs at most), independently initialised networks reach different functions that agree where the data constrain them and differ where they do not (deep-ensemble behaviour). That is exactly where epistemic error should concentrate. Whether this holds for 2-block branches with a shared encoder is an **empirical question** answered by §6.8.
5. **Small committees.** With $K=2$, $d$ is a variance estimate from two samples, so it is noisy. This motivates the branch-count ablation H.

**Diversity sources, ranked by how little they confound the experiment:**

| Rank | Source | Definition | Confound |
|---|---|---|---|
| 1 (**default**) | Independent init + independent dropout | Each branch has its own init seed; dropout masks are sampled per branch, which is the normal behaviour of separate modules | None: objective and data are unchanged |
| 2 | Per-branch independent masking | Branch $k$ gets its own mask $\mathcal M_k\sim$ uniform masking on the same target and trains on its own canvas $Y^{in,k}$. At inference all branches share one canvas | Mild: same marginal training distribution per branch, but the branches no longer see a shared canvas during training. No extra FLOPs, since branch blocks are separate anyway |
| 3 | Branch loss-dropout | Per sequence, each branch's loss is kept independently with prob. $1-p_{bd}$ ($p_{bd}=0.25$), renormalised by the number kept, never all dropped: a batch-level bootstrap | Each branch sees ~25% fewer target tokens |
| 4 | Disagreement regulariser | $\mathcal L_{div}=\lambda_{div}\cdot\frac1{\lvert\mathcal M\rvert}\sum_{i\in\mathcal M}\max(0,\kappa_0-d_i)$, $\kappa_0=0.05$ nats, $\lambda_{div}=0.01$ | **Strong:** it optimises the very signal under test, so disagreement can become artificial and uncorrelated with error. Used only if 1–3 fail, and results are then a property of the regularised model |

**Training-time monitoring.** Pairwise JSD between branches, and $d^{arg}$, are logged at every validation decode on a fixed 512-sentence val_select batch at pass 0. A monotone decay toward 0 is early evidence of shared-trunk collapse. **Losses that give the branches a shared target beyond the gold token make collapse worse:**
- consistency or agreement losses between branches;
- distillation of all branches toward one teacher distribution;
- the fused (mixture) loss.

None is used. Under the optional KD condition (D7) the shared distilled target removes data noise that would otherwise differ across branches, so collapse is re-measured separately there.

**Protocol.**
1. Train with source 1 **only**.
2. Measure and report collapse **first**, before any refinement result: median and mean $d$ at pass 0, $d^{arg}$ overall and on fused-error positions, CKA vs the seed-null, and oracle-minus-fused accuracy.
3. Pre-registered collapse criterion: $d^{arg}$ on fused-error positions < 2% **or** AUROC($d$) < 0.55 (§6.8). If it fires, it is reported as a finding (D4). Only then is source 2 tried (H_div), then 3, then 4, each as a separate arm.

### 6.8 Validation of disagreement as an uncertainty signal (H_dis)
This runs on val_eval, oracle-length canvases, with the reference checkpoint (3 seeds), using policy (b) as the trajectory generator so that every signal is scored on the same canvases.
- **Units:** primary is pass 0 (all positions, all scores fresh). Secondary is the pooled positions of passes $1..I-1$ at $I=4$, reported per pass.
- **Discrimination:** AUROC and AUPRC (with the error base rate) of $d$, $d^{arg}$, $u$, $\kappa$ and (later) $e$ for $z$. Two further measures match how selection actually works:
  - within-sentence AUROC, averaged over sentences that contain both classes;
  - **error capture at the Mask-Predict count**: the fraction of a sentence's errors inside the top-$n_1$ positions ($n_1=\lfloor 3T/4\rfloor$ at $I=4$).
- **Uncertainty:** cluster (sentence-level) paired bootstrap, 1,000 resamples, for every Δ vs $\kappa$; the seed std over 3 seeds.
- **Calibration:** $d$ and $\kappa$ are not probabilities. For each, an isotonic map to $P(z=1)$ is fit on val_select, and ECE (15 equal-mass bins) and Brier are reported on val_eval. For $e$, raw ECE is reported too.
- **Redundancy:** the Spearman $\rho(d,\kappa)$ over positions. Logistic models $z\sim\kappa$ and $z\sim\kappa+d$ are fit on val_select, and ΔAUROC is measured on val_eval. **If $\rho\ge0.9$ and the ΔAUROC CI includes 0, disagreement adds nothing**, whatever its standalone AUROC.
- **Decision (D4):** disagreement is retained as the refinement signal if AUROC($d$)−AUROC($\kappa$) **or** the combination ΔAUROC has a 95% CI excluding 0 **and** exceeds 2× its seed std. Otherwise policy (b) is the CEPR-Net default, and (c) is reported as a negative result.
- **Decomposition:** report $u=H(\bar p)$, $a=\frac1K\sum_kH(p_k)$ and $d$ separately (AUROC, mean by error class). **Ambiguity-churn check:** high-$a$, low-$d$ positions are genuinely ambiguous ones, where several tokens are acceptable and every branch knows it. For each policy, report the share of re-masked positions in the top aleatoric decile, and the flip rate there. Disagreement should select fewer of these than entropy (b-ent) and confidence (b). If it does not, it is churning on ambiguity rather than on model ignorance.
- **Downstream check: policies as controllers at matched forward passes.** Quality of policies (a)–(e) and the controls at $I\in\{2,4,8\}$, at equal $A$ and equal FLOPs. For each policy and pass, on oracle-length canvases, report three diagnostics:
  - **change rate:** the fraction of re-masked tokens whose prediction changes;
  - **repair rate:** the fraction that go wrong → right;
  - **damage rate:** the fraction that go right → wrong.

  Net repair = repair − damage, per re-masked token. Recent work reports that re-masking often reproduces the same token, so a policy with a low change rate is spending passes for nothing, and that is visible here before it shows up in BLEU.

---

## 7. Training procedure and losses

Per batch:
1. $H$ = encode($X$) with A2(i); $M$ = memory mix.
2. CMLM uniform masking: per row $n\sim\mathcal U\{1..T\}$; a uniformly random $n$-subset $\mathcal M$ is replaced by `[MASK]`, giving one **shared** canvas for all branches. Under diversity source 2, each branch gets its own canvas instead.
3. Run all $K$ branches; gather the masked rows before the head.
4. Loss (see the canonical definition below).

### 7.1 Canonical training loss (authoritative per D9.4; METH references this and does not redefine it)

$$\boxed{\ \mathcal L=\sum_{k=1}^{K}w_k\,\mathcal L_k+\lambda_{len}\,\mathcal L_{len}\ }$$

$$\mathcal L_k=\frac{1}{|\mathcal M_k|}\sum_{(b,i)\in\mathcal M_k}\Big[-\sum_{v\in\mathcal V^\circ}q^{ls}_{v}(y_{b,i})\log p_k(v\mid b,i)\Big],\qquad q^{ls}_v(y)=(1-\varepsilon_{ls})\mathbb 1[v=y]+\frac{\varepsilon_{ls}}{|\mathcal V^\circ|},$$

$$\mathcal L_{len}=\frac1B\sum_b-\log p(T_b\mid X_b).$$

- $\mathcal M_k$ is the set of masked valid positions in the batch seen by branch $k$. By default $\mathcal M_k=\mathcal M$, one shared mask. The mean is over all masked tokens in the batch (token-level, not per-sentence).
- $p_k$ is the restricted softmax over $\mathcal V^\circ$ (§4.2). Label smoothing spreads over $\mathcal V^\circ$ only.
- **Constants:** $w_k=1/K$ for all $k$, $\varepsilon_{ls}=0.1$, $\lambda_{len}=0.1$.

**There is no other term.** There is no fused-distribution loss, no gate, load-balance, consistency or distillation loss, and no stop or error loss (those heads are fit post hoc, §6.5–§6.6).

| Model | Branch terms | Masking | Other |
|---|---|---|---|
| CEPR-Net reference, A (no-A2), H (K=3×1, K=4×1), B′ (A2(iii)) | $K$ terms, $w_k=1/K$ | uniform, shared $\mathcal M$ | $\lambda_{len}=0.1$ |
| C (K=1×4 + A2), Mask-Predict | 1 term, $w_1=1$ | uniform | $\lambda_{len}=0.1$ |
| Vanilla NAT | 1 term, $w_1=1$ | 100% ($\mathcal M$ = all valid positions) | $\lambda_{len}=0.1$ |
| H_div source 2 | $K$ terms, $w_k=1/K$ | **independent** $\mathcal M_k$ per branch | — |
| H_div source 3 | branch term replaced by $\frac1{|\mathcal M|}\sum_{(b,i)\in\mathcal M}\sum_kw_{b,k}\,\mathrm{CE}_k(b,i)$ with $w_{b,k}=\frac{m_{b,k}}{\sum_{k'}m_{b,k'}}$, $m_{b,k}\sim\mathrm{Bernoulli}(0.75)$, resampled if all are 0 | uniform, shared | — |
| H_div source 4 | $K$ terms, $w_k=1/K$, $+\ \lambda_{div}\frac1{|\mathcal M|}\sum_{i\in\mathcal M}\max(0,\kappa_0-d_i)$ with $\lambda_{div}=0.01$, $\kappa_0=0.05$ | uniform, shared | — |
| AR baseline | token CE with $\varepsilon_{ls}=0.1$ over all $T+1$ target positions (incl. `[EOS]`), full vocabulary minus PAD/MASK | teacher forcing | no length head |

Here $\mathrm{CE}_k(b,i)$ is the bracketed term in $\mathcal L_k$.

**Each branch gets its own CE; there is no fused loss.**
- By Jensen, $-\log\bar p(y)\le\frac1K\sum_k-\log p_k(y)$, so the objective upper-bounds the fused NLL.
- It trains every branch as a complete predictor. This is required for $p_k$, $d$ and the single-branch diagnostics to mean anything.
- A fused (mixture) loss would let one branch specialise and the others go slack, which turns the branches into a mixture rather than a committee, and "disagreement" would then measure routing, not uncertainty.

Label smoothing is identical for all models. It inflates $a_i$ roughly uniformly and leaves the ranking by $d$ largely unaffected; this is noted, not corrected.

**Learned heads (§6.6) are fit post hoc with the decoder frozen; no gradient reaches the network.** SMART-style self-correction training of the decoder is **off** in all main comparisons (it would change the decoder for CEPR-Net and not for the baselines unless applied to all).

Optimiser and budget: METH v1.1 / D6 (fixed token budget, AdamW, warmup ≤ 10% of steps, clip 1.0, lr from one small grid on val_select per model family). Vanilla NAT is trained with 100% masking; Mask-Predict and every CEPR-Net variant with uniform masking.

---

## 8. Parameter counts (V = 4096, $S_{\max}=T_{\max}=64$, $d=256$, $h=4$)

Counted by building `torch.nn` modules (`TransformerEncoderLayer` / `TransformerDecoderLayer` with `norm_first=True`, `LayerNorm`, `MultiheadAttention`, `Embedding`, `Linear`) and summing `numel`. Script: `C:\Users\Dell\AppData\Local\Temp\claude\s\871868518532\scratchpad\arch_v02_counts.py`. The tied embedding is counted once; the output bias (V) is counted once.

Block sizes: an encoder block is 527,104 / 658,432 / 789,760 parameters and a decoder block is 790,784 / 922,112 / 1,053,440 parameters at $d_{ff}$ = 512 / 768 / 1024. The length head is 16,448. A2(i) is 9 ($n=3$); A2(iii) is 264,963.

### 8.1 Choice of reference

| Candidate (K=2×2, A2(i)) | Params | Train FLOP / token pair (S=T=32) | Est. tok/s (scaled from 800 at 11.48M) |
|---|---|---|---|
| R-L: $n=3$, $d_{ff}=1024$ | 7,686,473 | 46.7M | ~985 |
| R-L4: $n=4$, $d_{ff}=1024$ | 8,476,238 | 51.5M | ~893 |
| **R-M: $n=3$, $d_{ff}=768$** | **6,767,177** | 41.2M | **~1,120** |
| R-S: $n=3$, $d_{ff}=512$ | 5,847,881 | 35.7M | ~1,290 |

The benchmark model needs 57.5M FLOP per token pair (4+4 blocks, $d_{ff}=1024$, untied V=8000 head on all rows). The estimate assumes throughput ∝ 1/FLOPs, which is optimistic for small GEMMs, so it is a planning number only.

**Recommendation: R-M ($n=3$, $d_{ff}=768=3d$, K=2×2), 6,767,177 parameters.**
1. **Budget:** about 1.4× the per-token speed of the measured 11.5M model (est.), i.e. ~2.5 CPU-h per 10M training tokens (source + target) vs ~3.5 h at 800 tok/s. With ~60 CPU-h for Stages 5–8, this is the difference between finishing the finalist seeds or not.
2. **Regime:** at ~10M tokens per run every candidate is far over-parameterised for its data (compute-optimal sizes for this budget are well under 5M). A smaller model loses little, and wall-clock per run matters more.
3. **It keeps every structural ingredient:** 3 encoder depths (needed for cross-depth aggregation to be non-trivial) and 2 branches × 2 blocks (single-block branches would make the branch comparison nearly vacuous).
4. **R-S is rejected** because matching breaks: A2(iii) would need its encoder FFN cut from 512 to 340 (−34%, a confound), and K=3×2 cannot be matched at all. **R-L4 is rejected** as the slowest, gaining only a fourth encoder depth.

All matched counts below are for R-M. The Stage 4 measured throughput replaces the estimate before any long run (D6).

### 8.2 Reference breakdown (R-M)

| Part | Params |
|---|---|
| Token embedding (tied) $Vd$ | 1,048,576 |
| Positional tables $(S_{\max}+T_{\max})d$ | 32,768 |
| Output bias | 4,096 |
| Encoder, 3 × 658,432 | 1,975,296 |
| Encoder final LN | 512 |
| A2(i) | 9 |
| Length head $T_{\max}(d+1)$ | 16,448 |
| Decoder, 4 × 922,112 (2 branches × 2 blocks) | 3,688,448 |
| Branch final LNs, 2 × 512 | 1,024 |
| **Total** | **6,767,177** |

The post-hoc error head (353) and stop head (9) are fit after training and are reported separately. Including them would change Δ by < 0.01%.

### 8.3 D2-matched models (reference = 6,767,177)

| Model | Change for matching | Params | Δ% | A per pass |
|---|---|---|---|---|
| **CEPR-Net reference** (A2(i), K=2×2) | — | 6,767,177 | — | 4 |
| A: no cross-encoder | none needed (−9) | 6,767,168 | −0.000% | 4 |
| B: single decoder K=1×4, A2 on | none needed (−1 LN) | 6,766,665 | −0.008% | 4 |
| G: K=4×1 | none needed (+2 LNs) | 6,768,201 | +0.015% | 4 |
| G: K=3×1 | decoder $d_{ff}$ 768→**1367** | 6,767,438 | +0.004% | 3 |
| G (alt.): K=3×2 | decoder $d_{ff}$ 768→**169** | 6,768,191 | +0.015% | 6 |
| G (alt.): K=4×2 | impossible: +8.0% even at $d_{ff}=1$ | 10,456,649 at $d_{ff}$=768 | **+54.5%, unmatched** | 8 |
| Vanilla NAT (K=1×4, no A2) | none needed | 6,766,656 | −0.008% | 4 |
| Mask-Predict (K=1×4, no A2) | none needed | 6,766,656 | −0.008% | 4 |
| AR (3 enc + 4 causal dec, no length head) | none needed | 6,750,208 | −0.251% | — |
| AR deep-enc/shallow-dec 6+1 (M10; whether it runs is a METH decision) | encoder $d_{ff}$ 768→**1031** | 6,768,682 | +0.022% | — |
| AR + A2(i) (optional, LIT claim 1) | none needed | 6,750,217 | −0.251% | — |
| A′: A2(iii) instead of A2(i) | encoder $d_{ff}$ 768→**596** | 6,767,423 | +0.004% | 4 |
| A′ unmatched (same $d_{ff}$) | — | 7,032,131 | +3.915% (out of band) | 4 |

Notes:
- **K variants.** The primary K sweep holds total decoder depth at $K\cdot L_b=4$: K∈{1,2,4} at $L_b$ = 4/2/1. This is exactly matched in parameters *and* in $A$, but per-branch depth changes with K, and that confound is stated with every result. K=3 does not divide 4, so it uses 3×1 with a wider decoder FFN. The alternative that holds per-branch depth at 2 is matched only for K=3, and only with a degenerate FFN (169), so it is listed but not run. K=4×2 is unmatched.
- **Mask-Predict and the no-A2, K=1 cell coincide.** Reference, A, B and Mask-Predict form a 2×2 factorial {A2 on/off} × {K=2, K=1} at equal parameters and equal $A$, so the A2 × branches interaction is estimable without extra runs.

### 8.4 Memory (CPU, ~2.4 GB free)
- Weights: 27 MB. With AdamW state and gradients, ≈ 110 MB.
- Logits for 2k masked rows: 2k × 4096 × 4 B = 33.5 MB per branch, so ×K.
- Activations at ≤ 4k target tokens per batch fit comfortably. Use gather-then-head and gradient accumulation for larger effective batches.

---

## 9. FLOPs per sentence (fixes M7)

One multiply-add counts as 2 FLOPs. Values are per sentence at $S=T=32$ for the R-M sizes, with V=4096.

**Formulas:**
- Encoder: $n(8Sd^2+4Sdd_{ff}+4S^2d)$, plus A2 ($\approx0$) and the length head ($2dT_{\max}+2Sd$).
- Cross K/V: $K L_b\cdot4Sd^2$, computed **once** and cached across all $I$ passes, because $M$ is fixed.
- One decoder block, one pass: $12Td^2+4Tdd_{ff}+4T^2d+4TSd$. All $\hat T$ rows go through every block on every pass, because bidirectional self-attention changes every hidden state and allows no canvas KV cache.
- Head and scoring: $K(2dV+6V)$ per predicted row, over $R(I,T)$ rows (§6.3). Only re-predicted rows need logits.
- CEPR-Net total: $\text{enc}+\text{KV}+\ell\,[\,I\,K L_b\cdot\text{block}+K(2dV+6V)R\,]$.
- AR with KV cache, $T+1$ steps: $\text{enc}+L_{dec}4Sd^2+b\sum_{s=1}^{T+1}\big[L_{dec}(12d^2+4dd_{ff}+4sd+4Sd)+2dV\big]$ for beam $b$. The beam term is an upper bound, since step 1 has one hypothesis.

| Model | I | A | GFLOPs / sentence | sequential decoder steps | × AR greedy |
|---|---|---|---|---|---|
| **AR greedy (KV cache)** | — | — | **0.446** | 33 | 1.00 |
| AR beam 4 (separate row) | — | — | 1.296 | 33 | 2.91 |
| AR 6+1 greedy | — | — | 0.441 | 33 (1 layer each) | 0.99 |
| Vanilla NAT | 1 | 4 | 0.440 | 1 | 0.99 |
| Mask-Predict | 1 / 2 / 4 / 8 | 4 / 8 / 16 / 32 | 0.440 / 0.684 / 1.171 / 2.146 | I | 0.99 / 1.53 / 2.63 / 4.81 |
| **CEPR-Net K=2×2** | 1 / 2 / 4 / 8 | 4 / 8 / 16 / 32 | **0.508 / 0.786 / 1.341 / 2.452** | I | **1.14 / 1.76 / 3.01 / 5.50** |
| CEPR-Net K=2×2, ℓ=3 | 4 | 48 | 3.698 | 4 | 8.29 |
| CEPR-Net K=4×1 | 4 | 16 | 1.681 | 4 | 3.77 |
| CEPR-Net K=3×1 ($d_{ff}$=1367) | 4 | 12 | 1.528 | 4 | 3.43 |

Breakdown of CEPR-Net at I=4: encoder 0.129, cross K/V 0.034 (once), decoder blocks 0.839, heads and scoring 0.340.

**Honest reading.**
- At its default of I=4, CEPR-Net does about **3.0×** the arithmetic of greedy KV-cached AR and **1.15×** that of Mask-Predict at the same I. The extra 15% is entirely the K output heads: the head is 25% of CEPR-Net's FLOPs at V=4096.
- Its only possible speed advantage is in sequential steps (4 vs 33), plus the fact that the K branches of one pass are independent. With stacked weights, a pass has a sequential depth of $L_b=2$ blocks instead of 4. Whether this beats AR on the i7-1360P depends on (B, T, I) and must be **measured** at batch 1 and batch 32 (D3, D8).
- At B ≥ 32, AR steps become GEMMs and the FLOP ratio is expected to dominate, so we expect AR to win on throughput at I ≥ 2. This is a prediction, not a claim.
- Adaptive stopping (§6.5) reduces the effective I; FLOPs are reported at the mean passes actually used.

---

## 10. Pseudocode

### 10.1 Training (reference)
```
for X, Y, T in loader:                        # Y: (B,Tmax) gold, EOS-free; T: (B,) lengths
    Hs = encoder(X)                           # A2(i) inside: x_l = sum_k a[l,k] Hs[k]
    M  = LN_enc(sum_l softmax(s)[l] * Hs[l])
    L_len = CE(len_head(masked_mean(M, X)), T)
    n   = randint_per_row(1, T)               # n_b ~ U{1..T_b}
    msk = random_subset_mask(T, n)            # (B,Tmax) bool, valid positions only
    Yin = Y.masked_fill(msk, MASK)            # one shared canvas (diversity src 2: one per branch)
    loss = 0
    for k in range(K):                        # branches independent; may run as stacked bmm
        Hk = LN[k](branch[k](embed_tgt(Yin), M))
        logits = Hk[msk] @ E.T + b_out        # gather masked rows first
        logits[:, SPECIALS] = -inf            # restricted vocabulary
        loss += CE_ls(logits, Y[msk]) / K
    (loss + 0.1 * L_len).backward(); clip(1.0); adamw.step(); sched.step()
```

### 10.2 Inference (policies a–e, fixed I or adaptive)
```
def generate(X, I, policy, stop=None):
    M = memory(X); kv = cache_cross_kv(M)                     # once, reused by all passes
    Th = clamp(argmax(len_head(masked_mean(M, X))), 1, Tmax)   # (B,), Tmax = 64
    valid = arange(Tmax)[None] < Th[:, None]                  # (B,Tmax)
    Y = full((B, Tmax), MASK); sel = valid.clone()            # pass 0: everything
    d = zeros(B, Tmax); kap = ones(B, Tmax); age = zeros(B, Tmax)
    active = ones(B, bool)
    for t in range(I):
        rows = active.nonzero().squeeze(1)
        Yin = Y[rows].masked_fill(sel[rows], MASK)
        P = stack([softmax_restricted(head(branch[k](embed_tgt(Yin), kv[rows])))
                   for k in range(K)])                        # (K,b,Tmax,V); head on sel rows only in practice
        Pbar = P.mean(0)
        conf, yhat = Pbar.max(-1)
        jsd = H(Pbar) - H(P).mean(0)
        upd = sel[rows]
        Yold = Y[rows].clone()
        Y[rows]   = torch.where(upd, yhat, Y[rows])           # no chained indexing (m5)
        kap[rows] = torch.where(upd, 1 - conf, kap[rows])
        d[rows]   = torch.where(upd, jsd, d[rows])
        age[rows] = torch.where(upd, 0, age[rows] + 1)
        if stop is not None:
            done = stop(Y[rows], Yold, d[rows], kap[rows], t, valid[rows])   # (b,) bool
            active[rows[done]] = False
        if t == I - 1 or not active.any(): break
        n_next = floor(Th * (I - t - 1) / I)                  # per row (m5)
        active &= n_next > 0
        score = policy(d, kap, age, valid, t)                 # higher = re-mask first; invalid = -inf
        score = score.masked_fill(~valid, -inf)
        order = score.argsort(-1, descending=True)            # tie-break folded into score
        ranks = torch.empty_like(order).scatter_(1, order, arange(Tmax).expand(B, -1))
        sel = (ranks < n_next[:, None]) & valid & active[:, None]
    return strip(Y, Th)
```
`policy` returns: (a) seeded uniform noise; (b) `kap`; (c) `d + 1e-6*kap`; (d) `w*rank(d) + (1-w)*rank(kap)`; (e) `err_head(features)`; (b-ent) `u`; (b-mar) `1 - margin`; (b-flip) `flip + 1e-6*kap`, where `flip` is stored like `d` (set to `yhat != Yold` at updated positions). The no-change test inside `stop` uses `(Y == Yold).all(-1)`.

---

## 11. Stage 7 configurations (compact)

Implementation starts with the parallel configuration only (D1). The other three are compared in Stage 7 at the same reference budget. All of them use the same encoder, A2(i), canvas, losses and refinement loop. Matching is by decoder FFN width only when a model falls outside ±3%, and none does except where marked.

### 11.1 Hierarchical (coarse → fine), 2 coarse + 2 fine blocks
$$C_0[j]=\tfrac1{|\mathcal S_j|}\textstyle\sum_{t\in\mathcal S_j}Z[t]+P^{seg}_j,\quad\mathcal S_j=\{jr..jr{+}r{-}1\}\cap\text{valid},\quad r=4,$$
$$C=\mathrm{LN}_c(D^c(C_0,M)),\qquad\bar H=\mathrm{LN}_f\big(D^f(Z,[M+\tau_{src};\ C+\tau_{seg}])\big).$$
- The coarse level is a latent plan, trained end to end. Optionally, a bag-of-tokens loss per segment through the tied head is added.
- Params: 6,771,785 (+0.068%, matched; $P^{seg}$ = 4,096 and τ = 512).
- **FLOPs (M7a):** the K/V over $M$ is cached, but the K/V over $C$ ($4md^2$ per fine block) is recomputed **every pass**, because $C$ depends on the canvas. Totals: 0.366 GFLOPs at I=1 and 0.874 at I=4 (coarse blocks run on $m=T/r$ slots).
- With one fine branch there is no disagreement, so only policies (a), (b) and (e, without the $d$ features) apply.

### 11.2 Iterative (sequential branches within a pass)
$$Z^{(1)}=D^1(Z,M),\qquad Z^{(k)}=D^k(Z^{(k-1)}+Z,M),\qquad\bar H^k=\mathrm{LN}_k(Z^{(k)}),$$
with deep supervision through the tied head on every $\bar H^k$; the output is $\bar H^K$.
- *Unshared* 2×2: 6,767,177 (Δ 0, matched, equal $A$). I=1/4: 0.440 / 1.171 GFLOPs (one head at inference).
- *Shared*, 2 blocks × 2 applications: 4,922,953 (**−27.25%, unmatched**, the D2 exception). *Shared, parameter-matched*, 4 blocks × 2 applications: 6,767,177, with $A$ doubled; it is compared to the reference at equal $A$ (I halved).
- The inner steps are continuous (no argmax, gradients through all $K$); the outer passes are discrete. They are not double-counted, and comparisons use $A=I\cdot K\cdot L_b$.
- Disagreement between successive stage outputs ($p^{K-1}$ vs $p^K$) is a possible signal, reported as exploratory only.

### 11.3 Hybrid: 2 coarse blocks, then K=2 parallel fine branches × 1 block
The fine branches cross-attend to $[M;C]$ and are fused by the probability mean of §4.3; all disagreement policies apply.
- Params: 6,772,297 (+0.076%, matched).
- FLOPs: 0.434 GFLOPs at I=1 and 1.044 at I=4. The C K/V is recomputed every pass for both fine branches.

### 11.4 Gated-fusion variant of the parallel config
$$g_i=\mathrm{softmax}(W_g[\bar H^1_i;\dots;\bar H^K_i]+b_g),\quad W_g=0,\ b_g=0 \text{ at init},\qquad p^g_i=\textstyle\sum_kg_{i,k}p_k(\cdot\mid i).$$
- Params: 6,768,203 (+0.015%).
- Prediction and confidence use $p^g$. Disagreement stays the uniform JSD (D4), and the gate-weighted $H(p^g)-\sum_kg_kH(p_k)$ is reported as a secondary measure.
- Gate entropy and usage are reported (v0.1 §4.7 formulas).

---

## 12. Hypotheses: the directive's ablations A–H (D9.1), plus H_dis and H_div

The labels follow D9.1 exactly. Model definitions are in §3–§7, matched counts in §8.3, and per-model costs in §16.

**Decision rules:**
- **Screening (1 seed):** advance to 3 seeds if the point estimate favours the component by more than $\delta_{scr}$, the seed std of Mask-Predict measured in Stage 5. Otherwise record it as "not supported at screening".
- **Final (3 seeds):** the METH criterion: paired cluster-bootstrap 95% CI excludes 0 **and** \|Δ\| > 2× seed std. Holm correction over the final family.
- All quality comparisons are on val_eval with $\hat T$, at the same token budget, and report params, FLOPs at the I used, $A$, and latency.

| Label | Comparison (D9.1) | Hypothesis | Controlled comparison (exact models) | Retain if / reject if | Prio. | Seeds | New training? |
|---|---|---|---|---|---|---|---|
| **H_dis** | disagreement-vs-error validation | Disagreement $d$ predicts token errors better than confidence, or adds to it | §6.8 on oracle-length canvases: AUROC, AUPRC, rejection/capture curves of $d$ vs $\kappa$; $z\sim\kappa+d$ vs $z\sim\kappa$ | Retain $d$ as a signal per the D4 rule (§6.8). Reject if both ΔAUROC CIs include 0 or are ≤ 2× seed std, or if $\rho\ge0.9$ with no incremental gain. The collapse check (§6.7) is reported first | 1 | 3 (reference seeds) | no |
| **A / B** | encoder without (A) vs with (B) cross-encoder communication | Cross-depth **aggregation** (A2(i)) improves NAR quality | no-A2 (6,767,168) vs reference (6,767,177), I∈{1,4}, policy (b); plus the K=1 cell (K=1×4+A2 vs Mask-Predict) from the factorial (§8.3) | Final rule on quality at I=4. Rejection means "aggregation does not help", not that content-dependent communication fails (§3.1) | 2 | 3 | 1 arm |
| **C** | single decoder K=1×4 vs parallel K=2×2 | Parallel branches beat one decoder at equal params and equal $A$ | K=1×4 + A2 (6,766,665) vs reference, both with policy (b), I∈{1,4} | Final rule. FLOPs differ by the K heads (+15%), reported alongside | 3 | 3 | 1 arm |
| **D / E** | no refinement (D: I=1) vs disagreement-guided refinement (E: I∈{2,4,8}) | Refinement guided by $d$ improves quality, with diminishing returns | reference checkpoint: I=1 vs policy (c) at I∈{2,4,8} | Retain refinement if Q(4) > Q(1) by the final rule; diminishing returns if Q(8)−Q(4) < Q(4)−Q(1) | 4 | 3 (same checkpoints) | no |
| E-policy (sub-study of E) | selection policy at matched forward passes | Disagreement-based selection beats confidence, random and the cheap controls; the learned error head beats the best heuristic | policies (a), (b), (c), (d), (e), (b-ent), (b-mar), (b-flip) on the same checkpoint and count schedule, I∈{2,4,8}; change/repair/damage rates (§6.8) | Retain (c) or (d) if it beats (b) **and** the best cheap control by the final rule at I=4. Retain (e) if it beats the best heuristic by the final rule and AUROC($e$) > best heuristic AUROC. (b) > (a) is a sanity check | 4 | 3 (same) | no (post-hoc head, §6.6) |
| **F** | fixed refinement schedule vs adaptive refinement (threshold stopping) | Threshold stopping saves ≥ 30% of passes at ≤ δ quality loss vs fixed $I_{\max}=8$ | stop variants S1–S3 (§6.5) vs fixed $I_{\max}=8$; controls S0a (no-change) and S0b (mean confidence) | Retain the variant with the fewest mean passes that meets the quality constraint on val_eval; reject if none saves ≥ 30% | 5 | 3 (same) | no |
| **G** | fixed stopping (fixed I) vs learned stop head | The learned stop head S4 matches fixed-$I_{\max}$ quality with fewer passes | S4 (§6.5) vs fixed $I_{\max}=8$, and vs the best of S1–S3 | Same quality constraint as F; retain S4 if its mean passes are lower than the best threshold rule's, by bootstrap CI | 6 | 3 (same) | no (post-hoc head) |
| **H** | branch count K∈{1,2,3,4}, 4 total decoder blocks where possible | More branches give a more informative $d$ and better quality | K=1×4 (6,766,665), K=2×2 (reference), **K=3×1 with decoder $d_{ff}$ = 1367 (6,767,438)**, K=4×1 (6,768,201) | Screening rule on quality and on AUROC($d$). The per-branch-depth confound is reported | 7 | 1 | 2 arms (K=3×1, K=4×1); K=1 and K=2 reused |
| **H_div** | diversity mechanisms (only if collapse is observed) | A diversity source raises AUROC($d$) without hurting quality | reference (source 1) vs source 2 (per-branch masking), then 3, then 4 (§6.7) | Screening on AUROC($d$) and quality. **Conditional:** runs only if the collapse criterion fires, and is then promoted to priority 2 | cond. | 1 | 1 arm per source |
| Suppl. B′ | A2(iii) vs A2(i) | Content-dependent cross-depth attention beats aggregation | A2(iii), encoder $d_{ff}$ 596 (6,767,423) vs reference | Screening rule; advance only if A/B is retained or inconclusive | 8 | 1 | 1 arm |
| Suppl. A/B-AR | AR ± A2(i) (optional) | A2(i) helps NAR more than AR | (AR+A2 − AR) vs (reference − no-A2) | Screening; difference of differences | 9 | 1 | 1 arm |

Training arms beyond the baselines and the reference: no-A2 (×3), K=1×4+A2 (×3), K=3×1, K=4×1, A2(iii), and optionally AR+A2. That is **8–9 runs**, plus H_div arms only on collapse, at ~2.5 CPU-h per 10M tokens (est.). Everything else is evaluation on existing checkpoints. METH v1.1 owns the CPU-hour total and the cut line.

---

## 13. Consistency checks

| # | Issue | Resolution |
|---|---|---|
| C1 | Branches disagreeing on length | Impossible: length is fixed once from the encoder before any branch runs, and all branches share the canvas. Refinement never changes length. All specials are masked at canvas positions, so EOS cannot shorten the output (m4). |
| C2 | Token error under a wrong length | Defined only on oracle-length canvases (§5.3). The $\hat T=T$ subset is a robustness check. Quality always uses $\hat T$. |
| C3 | Prediction, confidence and disagreement from different distributions | All three come from the same uniform $\bar p$ (§4.3), so $u=a+d$ is exact. Under the Stage-7 gate, prediction and confidence use $p^g$ and disagreement stays uniform, as stated. |
| C4 | Stale scores | Scores are kept from the pass at which each position was last predicted (as Mask-Predict does). Age is tracked and is an error-head feature. Re-scoring visible tokens is meaningless without self-correction training. |
| C5 | Refinement off-by-one | Exactly $I$ passes; pass 0 predicts all positions; $n_t=\lfloor\hat T(I-t)/I\rfloor$ for $t=1..I-1$, per row. $I=1$ is pure NAR with the same weights. |
| C6 | Policies differing in compute | (a)–(e) share the count, passes and model, so they have equal $A$ and FLOPs up to the scoring cost (< 1%). |
| C7 | Learned heads seeing the reference | Labels and gold length are used only when fitting on training-split trajectories. Inference features use only model outputs and $\hat T$. Thresholds are tuned on val_select, evaluation is on val_eval, test is used once. |
| C8 | Per-branch distributions meaningful | Every branch has its own CE (§7), so $p_k$ is a trained predictor, and single-branch decodes are valid controls. |
| C9 | $d$ trivially 0 when branches collapse | Measured and reported first (§6.7). Policy (c) then reduces to (b) through the tie-break, and the tie-break fraction is reported. |
| C10 | Parameter vs compute matching | Parameters are matched (D2). FLOPs at the I used, $A$, and latency are reported separately (§9). Per-branch depth confounds the K sweep, and the confound is stated. |
| C11 | Cross K/V caching | Valid for every model whose memory is $M$ alone. Not valid for the $C$ part of hierarchical and hybrid, which is recomputed each pass and counted (§9, §11). |
| C12 | Pre-LN scale in the A2 mix | $\mathrm{LN}_{enc}$ is applied after the mix; DLCL weights are unconstrained. A2(iii) normalises its queries and keys/values with LN. |
| C13 | Mask-Predict vs the factorial cell | Mask-Predict = K=1×4 with no A2, trained with the same uniform masking and loss, so it serves both as baseline 3 and as a factorial cell. Vanilla NAT differs only by 100% masking and I=1. |

---

## 14. Failure modes

| # | Failure | Signal | Response |
|---|---|---|---|
| F1 | Branch collapse | $d^{arg}$ on errors < 2%, CKA ≥ seed-null, AUROC($d$) < 0.55 | Report as a finding; then diversity sources 2 → 3 → 4 (H_div) |
| F2 | $d$ only mirrors confidence | $\rho(d,\kappa)\ge0.9$, no incremental ΔAUROC | Keep (b) as the default; report the negative result |
| F3 | Common-mode errors | errors with low $d$ but high $\kappa$ | Report the error breakdown by ($d$, $\kappa$) quadrant (§6.7, point 3) |
| F4 | Mode mixing from token-level fusion | fused repetition rate > per-branch rates | Report; Stage 7 gate variant; single-branch decodes |
| F5 | Length errors dominate | length accuracy, $|\hat T-T|$ histogram | Length beam ℓ=3 as a reported variant (FLOPs ×ℓ on the decoder side) |
| F6 | Refinement oscillation or no gain | token flips per pass, quality flat in I | Report; D / E decides |
| F7 | Over-eager stopping | passes drop and quality drops | δ-constrained threshold selection on val_select |
| F8 | A2(i) stays at identity / A2(iii) gate stays shut | traces of $a_{l,k}$, $\alpha$, $\tanh(\alpha_l)$ | Report as a negative result; do not force |
| F9 | CPU OOM | RSS | ≤ 4k target tokens per batch; gather-then-head |
| F10 | "NAR is faster" fails | measured latency grid | Report as a function of (B, T, I); never as a single number |

---

## 15. Future work (suspended per D1)

Branch B (hierarchical parallel generation), Branch C (independent cooperative generation), multimodal extensions, merging small language models, and the per-position cross-layer attention A2(ii) are suspended. Of the v0.1 material, only the decoder configurations kept in §11 remain active. The rest can be revived from the v0.1 draft in version control if the active study finishes within budget.

---

## 16. Interfaces for methodology

METH v1.1 costs its budget from this table.

**Conventions:**
- Params are exact `torch.nn` counts at V=4096, $S_{\max}=T_{\max}=64$, $d=256$, $h=4$, with the encoder $d_{ff}=768$ unless noted.
- $A_{pass}$ is decoder-block evaluations per pass, so $A=I\cdot A_{pass}$.
- GFLOPs per sentence are at $S=T=32$, ℓ=1, with cross K/V cached, the head applied only to re-predicted rows, and the linear count schedule.
- Multiply by ℓ on the decoder side for a length beam. The FLOP terms scale roughly linearly in $T$, apart from the attention terms.
- Script: `C:\Users\Dell\AppData\Local\Temp\claude\s\871868518532\scratchpad\iface.py`.

| Model id | Definition | Params | Δ% vs ref | $A_{pass}$ | GFLOPs I=1 | I=4 | I=8 |
|---|---|---|---|---|---|---|---|
| `cepr_ref` | A2(i), K=2×2 (also ablation B) | 6,767,177 | — | 4 | 0.508 | 1.341 | 2.452 |
| `cepr_noA2` | ablation A | 6,767,168 | −0.000 | 4 | 0.508 | 1.341 | 2.451 |
| `cepr_K1` | ablation C: K=1×4 + A2(i) | 6,766,665 | −0.008 | 4 | 0.440 | 1.171 | 2.146 |
| `cepr_K3` | ablation H: K=3×1, decoder $d_{ff}$=1367 | 6,767,438 | +0.004 | 3 | 0.574 | 1.528 | 2.800 |
| `cepr_K4` | ablation H: K=4×1 | 6,768,201 | +0.015 | 4 | 0.644 | 1.681 | 3.063 |
| `cepr_a2iii` | suppl. B′: A2(iii), encoder $d_{ff}$=596 | 6,767,423 | +0.004 | 4 | 0.548 | 1.381 | 2.491 |
| `nat` | Vanilla NAT: K=1×4, no A2, 100% masking | 6,766,656 | −0.008 | 4 | 0.440 | — | — |
| `mask_predict` | K=1×4, no A2, uniform masking | 6,766,656 | −0.008 | 4 | 0.440 | 1.171 | 2.146 |
| `ar` | 3 enc + 4 causal dec, KV cache | 6,750,208 | −0.251 | — | greedy 0.446 (33 steps) | beam 4: 1.296 | — |
| `ar_a2` | AR + A2(i) (optional) | 6,750,217 | −0.251 | — | greedy 0.446 | — | — |
| `ar_6_1` | AR 6 enc + 1 dec, encoder $d_{ff}$=1031 (suppl., 1 seed) | 6,768,682 | +0.022 | — | greedy 0.441 | — | — |
| `s7_hier` | Stage 7 hierarchical 2c+2f | 6,771,785 | +0.068 | 4 (2 on slots) | 0.366 | 0.874 | 1.551 |
| `s7_iter` | Stage 7 iterative unshared 2×2 | 6,767,177 | 0.000 | 4 | 0.440 | 1.171 | 2.146 |
| `s7_iter_shared` | Stage 7 iterative shared 2 blk × 2 (**unmatched**) | 4,922,953 | −27.25 | 4 | 0.440 | 1.171 | 2.146 |
| `s7_hybrid` | Stage 7 hybrid 2c + 2×1 fine | 6,772,297 | +0.076 | 4 (2 on slots) | 0.434 | 1.044 | 1.857 |
| `s7_gated` | Stage 7 gated fusion, K=2×2 | 6,768,203 | +0.015 | 4 | 0.508 | 1.341 | 2.452 |

**Post-hoc heads** (not training runs): error head 353 params, stop head 9 params. Fitting cost is one inference trajectory at $I_{\max}=8$ over 20k training sentences, about 20k × 2.45 GFLOPs ≈ 49 TFLOPs. Head fitting itself is negligible.

**Training cost.** Use the estimated tok/s of §8.1 (~1,120 tok/s for `cepr_ref`), scaled per model by its training FLOPs per token pair. Replace these with Stage 4 measurements before any long run (D6).

---

## References (citations only; `literature_review.md` owns the review)

Transformer (Vaswani et al. 2017); pre-LN (Xiong et al. 2020); NAT (Gu et al. 2018); iterative refinement (Lee, Mansimov & Cho 2018); CMLM / Mask-Predict (Ghazvininejad et al. 2019); SMART (Ghazvininejad, Levy & Zettlemoyer 2020); DLCL (Wang et al. 2019); scalar mix (Peters et al. 2018); Flamingo tanh-gated cross-attention (Alayrac et al. 2022); deep ensembles (Lakshminarayanan et al. 2017; Fort et al. 2019); mutual-information uncertainty decomposition / BALD (Houlsby et al. 2011; Depeweg et al. 2018); query-by-committee (Seung et al. 1992); negative-correlation learning (Liu & Yao 1999); linear CKA (Kornblith et al. 2019); deep-encoder/shallow-decoder AR (Kasai et al. 2021); Universal Transformer (Dehghani et al. 2019).
