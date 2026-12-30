# Branch A: Mathematical Architecture (Draft v0.1)

**Status:** draft for review by the PI and the implementation agent. Nothing here has been run yet. Every number in this document is a design target or an analytic count; none is an empirical result.

**Scope:** a text-to-text **non-autoregressive** (NAR) encoder–decoder with
(A1) a hierarchical serial encoder, (A2) cross-encoder (cross-depth) communication, (A3) multiple decoder branches, (A4) a length-predicted `[MASK]` canvas, (A5) iterative Mask-Predict refinement, and (A6) a tied output head.
**There is no autoregressive fallback anywhere**: not at inference, not as a re-scorer, and not as a length decider. (Section 11 lists one *optional, training-data-side* use of an AR teacher, sequence-level distillation, and flags it for a PI decision.)

**Prior work borrowed from (citations only; the literature agent owns the full review):**
- Transformer, Vaswani et al. 2017; pre-LN, Xiong et al. 2020 / Wang et al. 2019.
- NAT: Gu et al. 2018, "Non-Autoregressive Neural Machine Translation".
- Iterative refinement: Lee, Mansimov & Cho 2018.
- CMLM / Mask-Predict: Ghazvininejad et al. 2019, the source of the length classifier, uniform masking and the re-masking schedule.
- SMART: Ghazvininejad et al. 2020, "Semi-Autoregressive Training Improves Mask-Predict Decoding", the source of self-correction training. Despite the name, there is no AR decoding at inference.
- GLAT: Qian et al. 2021, mentioned as an alternative only.
- DLCL: Wang et al. 2019, "Learning Deep Transformer Models for MT", for dynamic linear combination of layers.
- Scalar mix: Peters et al. 2018 (ELMo).
- ReZero / gated residuals: Bachlechner et al. 2020; also the zero-init gating in Flamingo (Alayrac et al. 2022).
- Mixture-of-experts load balancing: Shazeer et al. 2017; Fedus et al. 2021 (Switch).
- Linear CKA: Kornblith et al. 2019.
- Universal Transformer (weight-shared recurrence): Dehghani et al. 2019.
- Funnel-Transformer (sequence pooling): Dai et al. 2020.
- Sequence-level knowledge distillation: Kim & Rush 2016.

---

## 0. ASCII architecture diagram

```
                       SOURCE X  (B x S token ids)
                                  |
                 E_tok[X] + P_src[0..S-1]          (shared embedding, d)
                                  |
                               H_0 (B,S,d)
           +----------------------+--------------------------------------+
           |   A1 serial pre-LN encoder         A2 cross-depth paths      |
           |   H_0 -> [E_1] -> H_1 -> [E_2] -> H_2 -> ... -> [E_n] -> H_n |
           |     \________\__________\_________________/                  |
           |     (i)  DLCL input mix  x_l = sum_k a_{l,k} H_k  (k<l)      |
           |     (ii) per-position cross-layer attn  H_l[t] -> {H_k[t]}   |
           |     (iii) gated global cross-layer attn H_l -> [H_0..H_{l-1}]|
           +----------------------+--------------------------------------+
                                  |
              M = LN_enc( sum_l softmax(s)_l * H_l )   memory (B,S,d)
                  |                                   |
                  | mean-pool                         | (cross-attention K/V,
                  v                                   |  cached for all I iters
     A4 length head: softmax(W_len m + b) -> T_hat    |  and all branches)
                  | (length beam: top-l lengths)      |
                  v                                   |
  canvas Y^(0) = [MASK] x T_hat;  Z_0 = E_tok[Y] + P_tgt[0..T_hat-1]
                  |                                   |
   +--------------+-------- A3 decoder branches ------+---------------+
   | Config 1 PARALLEL:   Z_0 -> D^1 (L_b blk) -> H^1 --\              |
   |                      Z_0 -> D^2 (L_b blk) -> H^2 ---> gate g_t -> H |
   |                      ...   D^K            -> H^K --/              |
   | Config 2 HIERARCH.:  Pool_r(Z_0)+P_seg -> D^c (slots) -> C          |
   |                      Z_0 -> D^f (tokens, cross-attn to [M ; C]) -> H|
   | Config 3 ITERATIVE:  Z_0 -> D^1 -> +Z_0 -> D^2 -> ... -> D^K -> H   |
   |                      (shared or unshared weights; deep supervision) |
   | Config 4 HYBRID:     coarse D^c -> K parallel fine branches -> gate  |
   +--------------------------------+-----------------------------------+
                                    |
          A6 logits = H E_tok^T + b_out  (tied);  p = softmax;  argmax
                                    |
                 A5 Mask-Predict loop, t = 1..I-1 (I=1 -> pure NAR):
                 re-mask the n_t lowest-confidence tokens -> decode again
                 stop early if nothing changes or mean conf >= tau
                                    |
                     strip batch padding -> OUTPUT Y_hat
```

---

## 1. Notation

| Symbol | Meaning | Reference value |
|---|---|---|
| $B$ | batch size (sequences) | 16–64 |
| $S$ | source length (padded, per batch) | ≤ $S_{\max}=128$ |
| $T$ | gold target length (training) | ≤ $T_{\max}=128$ |
| $\hat T$ | predicted canvas length (inference) | ≤ $T_{\max}$ |
| $d$ | model width | 256 |
| $h$ | attention heads; $d_h=d/h$ | 4; 64 |
| $d_{ff}$ | FFN inner width | 1024 |
| $V$ | shared BPE vocabulary, including `[PAD] [UNK] [BOS] [EOS] [MASK]` | 8000 |
| $L_{enc}$ (also $n$) | encoder blocks | 3–4 |
| $L_{dec}$ | **total** decoder blocks summed over all branches | 4 |
| $K$ | number of decoder branches | 2 |
| $L_b$ | blocks per branch ($K L_b = L_{dec}$ in Configs 1 and 3) | 2 |
| $r$ | segment (pool) size, Config 2/4 | 4 |
| $m=\lceil T/r\rceil$ | number of coarse slots | ≤ 32 |
| $I$ | max refinement iterations (decoder passes); $I=1$ is pure NAR | 1, 4, 10 |
| $\ell$ | length-beam width | 1–3 |
| $E\in\mathbb R^{V\times d}$ | shared token embedding (encoder, decoder, output) | |
| $P^{src}\in\mathbb R^{S_{\max}\times d}$, $P^{tgt}\in\mathbb R^{T_{\max}\times d}$ | learned positional tables | |
| $H_l\in\mathbb R^{B\times S\times d}$ | residual stream after encoder block $l$ ($H_0$ = embeddings) | |
| $M\in\mathbb R^{B\times S\times d}$ | encoder memory passed to the decoder | |
| $Y^{(t)}\in V^{B\times\hat T}$ | canvas after decoder pass $t$ ($t=0..I-1$) | |
| $c^{(t)}\in[0,1]^{B\times\hat T}$ | per-token confidences | |
| $\mathcal M^{(t)}$ | set of masked positions at pass $t$ | |
| $H^k\in\mathbb R^{B\times T\times d}$ | final hidden state of branch $k$ | |
| $g\in\Delta^{K-1}$ per position | fusion gate | |
| $\mathrm{LN}$ | LayerNorm with gain and bias ($2d$ params) | |
| $\mathrm{MHA}(Q,KV,\text{mask})$ | multi-head attention with in/out projections ($4d^2+4d$ params) | |
| $\varepsilon_{ls}$ | label smoothing | 0.1 |
| $\lambda_{\cdot}$ | loss weights | see §7 |

---

## 2. A1: hierarchical serial encoder

Embedding (no embedding scaling and no embedding LN, as is usual for pre-LN; positions are learned):
$$H_0 = \mathrm{Dropout}\big(E[X] + P^{src}_{0:S}\big)\in\mathbb R^{B\times S\times d}.$$

A pre-LN block $\mathcal E_l$ acts on its input $x_l$, which is $H_{l-1}$ on the plain serial path or the A2(i) mix:
$$u_l = x_l + \mathrm{MHA}\big(\mathrm{LN}^{a}_l(x_l),\ \mathrm{LN}^{a}_l(x_l),\ \text{pad mask}_X\big)$$
$$H_l = u_l + W^{(2)}_l\,\mathrm{GELU}\big(W^{(1)}_l \mathrm{LN}^{f}_l(u_l) + b^{(1)}_l\big) + b^{(2)}_l,$$
where $W^{(1)}_l\in\mathbb R^{d_{ff}\times d}$ and $W^{(2)}_l\in\mathbb R^{d\times d_{ff}}$. In the MHA, $Q=\tilde x W_Q$, $K=\tilde x W_K$, $V=\tilde x W_V$ (all with bias); the heads are split and computed as $\mathrm{softmax}(QK^\top/\sqrt{d_h}+\text{mask})V$, then concatenated and multiplied by $W_O$.

"Hierarchical" means the depth index $l$ is the hierarchy: the states $H_1,\dots,H_n$ are different abstraction levels of the same source. A2 makes these levels jointly addressable.

Memory, using the A2(i) scalar mix by default:
$$M = \gamma\cdot \mathrm{LN}_{enc}\Big(\sum_{l=0}^{n}\alpha_l H_l\Big),\qquad \alpha=\mathrm{softmax}(s),\ s\in\mathbb R^{n+1},\ \gamma\in\mathbb R.$$
**Init:** $s=(0,\dots,0,4)$ so that about 93% of the weight is on $H_n$, and $\gamma=1$; the model therefore starts close to the standard "last layer + final LN" encoder.

---

## 3. A2: cross-encoder (cross-depth) attention

Each variant is a strict superset of the plain serial path, and each is **initialised to (approximately) the identity on that path**, so that any measured gain is attributable to the cross-depth route.

### A2(i) Learned softmax / linear aggregation (DLCL + scalar mix): cheap baseline
Two parts:
1. **Memory scalar mix** (ELMo-style), defined above: $n+2$ params.
2. **DLCL-style input mixing:** for $l\ge 2$,
$$x_l=\sum_{k=0}^{l-1} a_{l,k}\,H_k,\qquad a_{l,k}\in\mathbb R \text{ (unconstrained)},\quad \text{init } a_{l,k}=\mathbb 1[k=l-1],$$
and $x_1=H_0$. Params: $\sum_{l=2}^{n} l = \tfrac{n(n+1)}{2}-1$.
Pre-LN already normalises inside each block, so no per-term LN is needed. This differs from DLCL, which uses per-term LN in a post-LN setting.
- Total A2(i) params: $P_{A2(i)} = (n+2) + \tfrac{n(n+1)}{2}-1$. That is **10** for $n=3$ and **15** for $n=4$.
- Cost: $O(B\,S\,n^2 d)$ multiply-adds, which is negligible.

### A2(ii) Per-position cross-layer attention
After block $l$ (for $l\ge1$), each position $t$ of $H_l$ queries the states of **all previous depths at the same position**:
$$q_{l,t}=W^{x}_Q\,\mathrm{LN}^{x}(H_l[t]),\quad k_{j,t}=W^{x}_K\,\mathrm{LN}^{x}(H_j[t]),\quad v_{j,t}=W^{x}_V\,\mathrm{LN}^{x}(H_j[t]),\quad j=0..l$$
$$\beta_{l,t,j}=\mathrm{softmax}_j\Big(\tfrac{q_{l,t}^\top k_{j,t}}{\sqrt{d_h}} + e_{l,j}\Big)\ (\text{per head}),\qquad \tilde H_l[t]=H_l[t]+\rho_l\cdot W^{x}_O\sum_{j\le l}\beta_{l,t,j}v_{j,t}.$$
- $e_{l,j}$ is a learned depth bias, which tells the attention which depth each key came from.
- $\rho_l$ is a scalar initialised to 0 (ReZero), so the variant starts as the identity.
- The projections $W^x_{\{Q,K,V,O\}}$ are **shared across layers** to keep the parameter count small.
- The keys and values of $H_j$ are computed once and reused by every later $l$.
- $\tilde H_l$ replaces $H_l$ as the next block's input and in the memory mix.
- Params: $4d^2+4d$ (shared) $+\,2d$ (LN) $+\sum_l (l+1)$ (depth bias) $+\,n$ ($\rho$). For $n=4$: $263{,}168+512+14+4=263{,}698$.
- Cost: projections $O(BSnd^2)$; attention $O(B\,S\,n^2 d)$, i.e. the stated $O(T L^2 d)$ per sequence. At $n\le4$ this is cheap; the projection term dominates.

### A2(iii) Gated global cross-layer attention
Layer $l$'s states attend to **all positions of all previous depths**, through a sigmoid gate that starts almost closed:
$$\mathcal K_l=[\,H_0;H_1;\dots;H_{l-1}\,]+[\,\delta_0;\dots;\delta_{l-1}\,]\in\mathbb R^{B\times lS\times d}\quad(\delta_j\in\mathbb R^d \text{ is a depth embedding broadcast over positions})$$
$$\tilde H_l = H_l + \sigma(\,w_{g,l}^\top \mathrm{LN}^{g}_l(H_l) + b_{g,l}\,)\odot \mathrm{MHA}^{g}_l\big(\mathrm{LN}^{g}_l(H_l),\ \mathrm{LN}^{kv}(\mathcal K_l),\ \text{pad mask}\big)$$
- The gate is computed per position, and $b_{g,l}=-5$ at init, so $\sigma\approx0.007$: the variant starts as $\approx$ the identity.
- $w_{g,l}$ is initialised to 0.
- Params: if $\mathrm{MHA}^g$ is unshared, $(n-1)(4d^2+4d)$ plus the LNs and gates. Sharing it across layers gives $\approx 4d^2$.
- Cost: $O(B\,S\cdot lS\cdot d)$ per layer, so $O(B\,S^2 n^2 d)$ in total. This is the most expensive variant.

### Which variant first
**Implement A2(i) first.**
1. It costs 10–15 parameters and essentially zero FLOPs, so it cannot confound parameter-matched branch comparisons in A3.
2. It is the required baseline: A2(ii) and A2(iii) are only interesting if they beat (i).
3. It is numerically safe (identity init, no new attention), which matters on a CPU budget where re-runs are expensive.

Then implement **A2(iii) with shared weights** as the "real" cross-depth attention test (H1b), and A2(ii) as the cheap intermediate. Because A2(ii) and A2(iii) add 0.26M or more parameters, they must be compared against a baseline with the same parameter count. Do this by giving the "none / (i)" baseline the same extra parameters as one more encoder FFN width increment (see §8.3).

---

## 4. A3: decoder branches

### 4.1 Common decoder block
A decoder block $\mathcal D$ acting on $z\in\mathbb R^{B\times T\times d}$ with memory $M$:
$$z \leftarrow z + \mathrm{MHA}^{self}(\mathrm{LN}(z),\mathrm{LN}(z),\text{canvas pad mask})\quad\textbf{(no causal mask: fully bidirectional)}$$
$$z \leftarrow z + \mathrm{MHA}^{cross}(\mathrm{LN}(z), M, \text{src pad mask})$$
$$z \leftarrow z + \mathrm{FFN}(\mathrm{LN}(z))$$
Canvas input: $Z_0 = \mathrm{Dropout}(E[Y]+P^{tgt}_{0:T})$. A branch $D^k$ is a stack of $L_b$ such blocks followed by its own final $\mathrm{LN}_k$, giving $\bar H^k=\mathrm{LN}_k(D^k(Z_0,M))$.

**Parameter-matching principle (applies to every config).** Every config, and the single-decoder baseline, uses **exactly $L_{dec}$ decoder blocks of identical shape** ($1{,}053{,}440$ params each at the reference sizes). Configs may differ only by $O(Kd)$ glue parameters: gates, extra LNs, segment/type embeddings. These glue counts are reported exactly in §8, and the tolerance is $|\Delta N|/N<0.5\%$; the realised differences are 0.005–0.12%. Weight-shared variants are the single exception, and are matched in two explicitly labelled ways (§4.4).

### 4.2 Config 1: parallel
$K$ branches, each with $L_b=L_{dec}/K$ blocks, all reading the same $Z_0$ and $M$:
$$\bar H^k=\mathrm{LN}_k(D^k(Z_0,M)),\quad k=1..K$$
$$g_t=\mathrm{softmax}\big(W_g[\bar H^1_t;\dots;\bar H^K_t]+b_g\big)\in\Delta^{K-1},\quad W_g\in\mathbb R^{K\times Kd}$$
$$H_t=\sum_k g_{t,k}\,\bar H^k_t\qquad(\text{hidden-state fusion; default})$$
- **Init:** $W_g=0$ and $b_g=0$, so the gate starts uniform.
- **Option, logit fusion:** $p_t=\sum_k g_{t,k}\,\mathrm{softmax}(\bar H^k_t E^\top+b)$, a mixture in probability space. It is more interpretable but costs $K\times$ the head FLOPs at inference.
- **Option, depth-specialised memory:** each branch reads its own scalar mix $M^k=\gamma^k\mathrm{LN}(\sum_l\alpha^k_l H_l)$ ($K(n+2)$ params). This gives branches an *input-side* reason to specialise and couples A2 with A3.
- Glue params: $K^2 d+K$ (gate) plus $(K-1)\cdot 2d$ (extra final LNs relative to the baseline).

### 4.3 Config 2: hierarchical (coarse → fine)
Pad the canvas to $m r$ positions with `[PAD]` (masked everywhere). Then:
$$C_0[j]=\frac{1}{|\mathcal S_j|}\sum_{t\in\mathcal S_j} Z_0[t] + P^{seg}_j,\quad \mathcal S_j=\{jr,\dots,jr+r-1\}\cap\{\text{valid}\}$$
$$C=\mathrm{LN}_c(D^c(C_0,M))\in\mathbb R^{B\times m\times d}\qquad(L_c \text{ blocks over slots})$$
$$\bar H=\mathrm{LN}_f\big(D^f(Z_0,\ [\,M+\tau_{src}\,;\ C+\tau_{seg}\,])\big)\qquad(L_f \text{ blocks over tokens})$$
- The fine branch conditions on the coarse plan **through its existing cross-attention**: its memory is the concatenation of $M$ (length $S$) and $C$ (length $m$), with type embeddings $\tau_{src},\tau_{seg}\in\mathbb R^d$.
- This adds **zero** attention parameters, which keeps the parameter match exact up to $P^{seg}$ ($\lceil T_{\max}/r\rceil d$) and $\tau$ ($2d$).
- Constraint: $L_c+L_f=L_{dec}$. Reference split: $2+2$.
- Supervision of $C$ is resolved in §10, C1.

### 4.4 Config 3: iterative (sequential branches inside one pass)
$$Z^{(0)}=Z_0,\qquad Z^{(k)}=D^{k}\big(Z^{(k-1)}+\mathbb 1[k>1]\,Z_0,\ M\big),\qquad \bar H^k=\mathrm{LN}_k(Z^{(k)})$$
with **input re-injection** of the canvas embedding and **deep supervision** (each $\bar H^k$ is decoded through the shared head and contributes to the loss). The output is $\bar H^K$.
- *Unshared* ($D^k$ distinct, $L_b=L_{dec}/K$): parameter-matched to the baseline up to $(K-1)2d$. Its only differences from a deep single decoder are the re-injection and the deep supervision. This is deliberate, because it isolates those two ingredients.
- *Shared* ($D^k\equiv D$): Universal-Transformer-style. There are two matched comparisons:
  - (a) **compute-matched**: $L_b=L_{dec}/K$ with $K$ applications. This has $1/K$ of the parameters, reported as such.
  - (b) **parameter-matched**: $L_b=L_{dec}$ applied $K$ times. This has $K\times$ the FLOPs, reported as such.
- The inner $K$ steps are **continuous**: hidden states are passed with no argmax and no re-masking. The outer refinement iterations $I$ (A5) are **discrete**. See §10, C2.

### 4.5 Config 4: hybrid
A coarse slot-level branch ($L_c$ blocks), then $K$ parallel fine branches ($L_f$ blocks each). Each fine branch cross-attends to $[M;C]$, and the branches are fused by the Config-1 gate. Constraint: $L_c+K L_f=L_{dec}$. Reference: $L_c=2$, $K=2$, $L_f=1$.

### 4.6 Baseline
A single decoder of $L_{dec}$ blocks plus one final LN. This is the $K=1$ case of Config 1 with the gate removed.

### 4.7 Branch-specialisation metrics
All metrics are computed on a held-out set, at decoder pass $t=0$ (fully masked canvas) and also at a mid-refinement pass, over **valid masked positions only**. Let $X^k\in\mathbb R^{N\times d}$ stack $\bar H^k_t$ over those $N$ positions, centred column-wise.
- **Linear CKA** (Kornblith et al. 2019):
$$\mathrm{CKA}(X^i,X^j)=\frac{\|X^{j\top}X^i\|_F^2}{\|X^{i\top}X^i\|_F\,\|X^{j\top}X^j\|_F}\in[0,1].$$
  - Report the full $K\times K$ matrix.
  - **Null reference:** CKA between the final states of two baselines that differ only in seed. Branch CKA well below that null means the branches represent different things.
- **Per-branch accuracy:** $\mathrm{acc}_k=\frac1N\sum \mathbb 1[\arg\max_v(\bar H^k_tE^\top+b)_v=y_t]$.
  - Also report the fused accuracy and the **oracle accuracy** $\frac1N\sum\mathbb 1[\exists k:\ \hat y^k_t=y_t]$. The oracle-minus-fused gap measures complementarity the gate failed to exploit.
- **Gate entropy:**
  - Per-token: $\bar{\mathcal H}_{tok}=\frac1N\sum_t \frac{-\sum_k g_{t,k}\log g_{t,k}}{\log K}$, which measures how much each token is routed to a single branch.
  - Usage: $\mathcal H_{use}=\frac{-\sum_k \bar g_k\log\bar g_k}{\log K}$ with $\bar g=\frac1N\sum_t g_t$, which measures how balanced the branches are overall.
  - Reading them together: healthy specialisation shows low $\bar{\mathcal H}_{tok}$ with high $\mathcal H_{use}$. Collapse shows low values on both.
- **Agreement rate:** $\mathrm{agree}_{ij}=\frac1N\sum_t\mathbb 1[\hat y^i_t=\hat y^j_t]$. Also report it conditioned on at least one branch being wrong.
- **Gate–correctness correlation (diagnostic):** the point-biserial correlation between $g_{t,k}$ and $\mathbb 1[\hat y^k_t=y_t]$.

### 4.8 Gate collapse and mitigation (OPTIONAL, off by default)
The gate can drive $\bar g\to e_k$. After that, branch $k'\ne k$ receives vanishing gradient through the fused loss and the model degenerates into a smaller single decoder. Mitigations, flagged optional:
1. **Load balancing** on batch-mean usage (Shazeer 2017 / Switch-style, written here for a soft gate):
$$\mathcal L_{bal}=\mathrm{KL}(\bar g\,\|\,\mathcal U_K)=\sum_k \bar g_k\log(K\bar g_k),\quad\lambda_{bal}=0.01.$$
   This penalises imbalance only at batch level, so per-token routing is still allowed.
2. **Branch dropout:** with probability $p_{bd}=0.1$ per sequence, zero one random branch's gate and renormalise. Never drop all branches.
3. **Per-branch auxiliary CE** (§7) keeps every branch a competent predictor even when it is un-gated. This is also needed for $\mathrm{acc}_k$ to be meaningful.

Report all metrics with and without each mitigation (H4).

---

## 5. A4: output canvas and length

**Length predictor** (CMLM-style classification, computed from a mean pool rather than a `[LENGTH]` token):
$$\bar m=\frac{\sum_s \mathbb 1[x_s\ne\text{PAD}]\,M_s}{\sum_s \mathbb 1[x_s\ne\text{PAD}]}\in\mathbb R^{B\times d},\qquad p(T{=}j\mid X)=\mathrm{softmax}(W_{len}\bar m+b_{len})_j,\ j\in\{1..T_{\max}\}$$
with $W_{len}\in\mathbb R^{T_{\max}\times d}$.
- Training uses the gold $T$. Inference uses $\hat T=\arg\max_j p(j\mid X)$.
- **Length beam:** take the top-$\ell$ lengths. Decode each candidate canvas independently (they are batched as $B\ell$ rows padded to $\max\hat T$). Pick
$$\hat Y=\arg\max_{c}\frac1{\hat T_c}\sum_t\log c^{(final)}_{c,t}.$$
  This is the CMLM selection rule. The length log-probability can be added with weight $\eta$ (default 0).
- **Canvas:** $Y^{(0)}=[\texttt{MASK}]^{\hat T}$, with positions $0..\hat T-1$ from the learned $P^{tgt}$.
- Decoder self-attention is **fully bidirectional**; only padding positions are masked.
- **Vocabulary restriction:** at valid canvas positions, the logits of `[PAD]`, `[MASK]` and `[BOS]` are set to $-\infty$, so the length is fixed by $\hat T$, as in CMLM.

---

## 6. A5: iterative refinement (Mask-Predict) and stopping

**Indexing** (one decoder pass per step; the total number of passes is $I$):
$$\text{pass } 0:\ \mathcal M^{(0)}=\{0..\hat T{-}1\},\quad Y^{(0)}=\mathrm{ParallelDecode}(\texttt{MASK}^{\hat T}, M)$$
$$\text{pass } t=1..I{-}1:\ n_t=\Big\lfloor \hat T\,\frac{I-t}{I}\Big\rfloor,\quad \mathcal M^{(t)}=\mathrm{argbottom}_{n_t}\big(c^{(t-1)}\big),\quad Y^{(t)}=\mathrm{Refine}(Y^{(t-1)},\mathcal M^{(t)},M).$$
Here $\mathrm{Refine}$ replaces the positions in $\mathcal M^{(t)}$ with `[MASK]`, runs the **same** decoder (all branches plus fusion), and then updates only the masked positions:
$$Y^{(t)}_j=\begin{cases}\arg\max_v p^{(t)}_j(v) & j\in\mathcal M^{(t)}\\ Y^{(t-1)}_j & \text{otherwise}\end{cases},\qquad c^{(t)}_j=\begin{cases}\max_v p^{(t)}_j(v) & j\in\mathcal M^{(t)}\\ c^{(t-1)}_j&\text{otherwise}\end{cases}$$
- **Pure-NAR ablation:** $I=1$. This is the identical model with the identical weights; only the loop count changes.
- If $n_t=0$, stop.

**Adaptive stopping** (applied per sequence; finished rows are removed from the batch so that CPU compute is actually saved). Stop sequence $b$ after pass $t\ge1$ if any of the following holds:
1. **No change:** $Y^{(t)}_b=Y^{(t-1)}_b$.
2. **Confident:** $\frac1{\hat T}\sum_j c^{(t)}_{b,j}\ge\tau$, with $\tau=0.9$ tuned on dev. This check is also allowed after pass 0, so a sufficiently confident sequence uses one pass.
3. $t=I-1$.

**Optional learned stopping head:**
$$q^{(t)}_b=\sigma\big(w_s^\top\,\mathrm{sg}[\mathrm{mean}_j H^{(t)}_{b,j}]+u_s\,\bar c^{(t)}_b+b_s\big)\qquad (d+2\ \text{params})$$
- $\mathrm{sg}$ is stop-gradient, so the head cannot distort the representations.
- Target: $y^{stop}=\mathbb 1[\text{token error rate of }Y^{(t)}\le\epsilon_{stop}]$ with $\epsilon_{stop}=0.05$, computed on the model's own training-time predictions.
- Loss: BCE with weight $\lambda_{stop}=0.1$.
- Rule: stop when $q>0.5$, in addition to rules 1–3.

**Making refinement learnable:**
1. **Uniform masking (CMLM):** for each training target, sample $n\sim\mathcal U\{1,\dots,T\}$ and mask a uniformly random subset of size $n$. The loss is computed on masked positions only. This trains the model on the full range of conditioning states that Mask-Predict visits.
2. **Optional SMART-style self-correction** (with probability $p_{smart}=0.5$ per batch):
   - (a) Mask as in step 1 and run the model **without gradient**.
   - (b) Fill the masked positions with the model's argmax, giving $\tilde Y$; this contains the model's own errors.
   - (c) Re-mask a fresh uniform subset of $\tilde Y$ and train to predict the **gold** tokens at the re-masked positions *and* at the visible positions that came from (b). The latter teaches the model to correct its own mistakes rather than only fill holes.
   - Cost: one extra forward pass without gradient.
3. Alternative (not default): GLAT-style glancing sampling.

---

## 7. A6: output head and losses

**Head:** $\mathrm{logits}=H E^\top+b_{out}$. The weight is tied to $E$; $b_{out}\in\mathbb R^V$ is a separate bias. Then $p=\mathrm{softmax}$, $\hat y=\arg\max$, and finally trailing padding is removed: positions $\ge\hat T_b$ of a batch-padded canvas, plus any `[EOS]` and everything after it, which only arises if a training target contains `[EOS]`; targets are stored without `[EOS]`. **No AR step exists anywhere in decoding.**

**Losses.** Let $\mathcal M$ be the masked set and $q^{ls}$ the label-smoothed target with $\varepsilon_{ls}=0.1$:
$$\mathcal L_{tok}=\frac1{|\mathcal M|}\sum_{t\in\mathcal M}\mathrm{CE}\big(q^{ls}(y_t),\,p_t\big)\quad(\text{fused output})$$
$$\mathcal L_{len}=-\log p(T\mid X),\qquad \lambda_{len}=0.1$$
$$\mathcal L_{br}=\frac1K\sum_k\frac1{|\mathcal M|}\sum_{t\in\mathcal M}\mathrm{CE}\big(q^{ls}(y_t),\mathrm{softmax}(\bar H^k_tE^\top+b)\big),\qquad\lambda_{br}=0.3\ \ (\text{Config 1/4; deep supervision for Config 3})$$
$$\mathcal L_{bow}=\frac1{m}\sum_j\mathrm{BCE}\big(\sigma(C_jE^\top+b),\ \mathbb 1[v\in y_{\mathcal S_j}]\big)\ \text{(averaged over }V\text{)},\qquad\lambda_{bow}=0.1\ \ (\text{Config 2/4, optional})$$
$$\mathcal L=\mathcal L_{tok}+\lambda_{len}\mathcal L_{len}+\lambda_{br}\mathcal L_{br}+\lambda_{bow}\mathcal L_{bow}+\lambda_{bal}\mathcal L_{bal}+\lambda_{stop}\mathcal L_{stop}.$$
The last four terms are optional and are zeroed in the minimal Stage-3 config, except that $\mathcal L_{br}$ is recommended there.

---

## 8. Tensor shapes, parameters, complexity

### 8.1 Tensor shape spec

| Module | Input(s) | Output | Notes |
|---|---|---|---|
| Token embedding $E$ | $X$: (B,S) int | (B,S,d) | shared with decoder and head |
| Src pos $P^{src}$ | indices (S) | (S,d), broadcast | |
| Encoder block $\mathcal E_l$ | (B,S,d), mask (B,S) | (B,S,d) | attn probs (B,h,S,S) |
| A2(i) input mix | $\{H_k\}_{k<l}$: l×(B,S,d) | (B,S,d) | scalars $a_{l,k}$ |
| A2(ii) per-pos x-layer | $H_l$ and $\{H_j\}_{j\le l}$ | (B,S,d) | scores (B,S,h,l+1) |
| A2(iii) global x-layer | $H_l$ (B,S,d); $\mathcal K_l$ (B,lS,d) | (B,S,d) | scores (B,h,S,lS); gate (B,S,1) |
| Memory mix + LN | (n+1)×(B,S,d) | $M$: (B,S,d) | |
| Length head | $M$, mask → $\bar m$ (B,d) | (B,$T_{\max}$) logits | |
| Canvas embed | $Y$: (B,T) int | $Z_0$: (B,T,d) | `[MASK]` ids at pass 0 |
| Decoder block | (B,T,d), $M$ (B,S,d) | (B,T,d) | self (B,h,T,T); cross (B,h,T,S) |
| Branch $D^k$ (C1) | $Z_0$, $M$ | $\bar H^k$: (B,T,d) | K of them; can run as a (K·B) batch if weights are stacked |
| Gate | concat (B,T,K·d) | $g$: (B,T,K) | |
| Fusion | $g$, K×(B,T,d) | $H$: (B,T,d) | |
| Pool (C2) | $Z_0$ padded (B,m·r,d) | $C_0$: (B,m,d) | reshape (B,m,r,d) then masked mean |
| Coarse branch | (B,m,d), $M$ | $C$: (B,m,d) | self (B,h,m,m) |
| Fine memory concat | $M$ (B,S,d), $C$ (B,m,d) | (B,S+m,d) | cross (B,h,T,S+m) |
| Head | $H$ (B,T,d) | logits (B,T,V) | at refinement passes, only the $n_t$ masked rows are needed: (B,$n_t$,V) |
| Per-branch head (train) | K×(B,T,d) | K×(B,|M|,V) | gather masked rows first |
| Stop head | (B,d), (B,1) | (B,1) | |
| Length beam | — | rows B·ℓ | |

### 8.2 Parameter-count formulas
LN: $2d$. MHA: $4d^2+4d$. FFN: $2d\,d_{ff}+d_{ff}+d$.
- Encoder block: $P_e=(4d^2+4d)+(2dd_{ff}+d_{ff}+d)+2\cdot2d$.
- Decoder block: $P_{dec}=2(4d^2+4d)+(2dd_{ff}+d_{ff}+d)+3\cdot2d$.
- Embeddings: $Vd+S_{\max}d+T_{\max}d$. Output bias: $V$. Length head: $T_{\max}(d+1)$.
- A2(i): $(n+2)+\frac{n(n+1)}2-1$. Gate: $K^2d+K$. $P^{seg}$: $\lceil T_{\max}/r\rceil d$. Type embeddings: $2d$.

$$N_{base}=Vd+(S_{\max}+T_{\max})d+V+L_{enc}P_e+2d+P_{A2}+T_{\max}(d+1)+L_{dec}P_{dec}+2d.$$
- Config 1: $N_{base}+(K-1)2d+K^2d+K$.
- Config 2: $N_{base}+2d+\lceil T_{\max}/r\rceil d+2d$.
- Config 3 (unshared): $N_{base}+(K-1)2d$.
- Config 4: $N_{base}+2\cdot2d+K^2d+K+\lceil T_{\max}/r\rceil d+2d$.

### 8.3 Concrete counts ($d=256$, $h=4$, $d_{ff}=1024$, $V=8000$, $S_{\max}=T_{\max}=128$, $r=4$, $K=2$, $L_{dec}=4$)

| Component | Formula | Params |
|---|---|---|
| Token embedding (tied) | $Vd$ | 2,048,000 |
| Src + tgt positional | $2\cdot128\cdot256$ | 65,536 |
| Output bias | $V$ | 8,000 |
| One encoder block | $263{,}168+525{,}568+1{,}024$ | 789,760 |
| One decoder block | $2\cdot263{,}168+525{,}568+1{,}536$ | 1,053,440 |
| Encoder final LN | $2d$ | 512 |
| A2(i), $n=3$ / $n=4$ | | 10 / 15 |
| A2(ii) (shared, $n=4$) | | 263,698 |
| Length head | $128\cdot257$ | 32,896 |
| Decoder final LN (per branch) | $2d$ | 512 |
| Gate ($K=2$) | $K^2d+K$ | 1,026 |
| Segment pos + type emb. | $32\cdot256+512$ | 8,704 |
| Stop head (optional) | $d+2$ | 258 |

**Totals** (excluding the optional stop head):

| Model | $L_{enc}=3$ | $L_{enc}=4$ | Δ vs baseline |
|---|---|---|---|
| Baseline (single decoder, 4 blocks) | 8,738,506 | 9,528,271 | — |
| **Config 1** parallel, K=2×2 | **8,740,044** | 9,529,809 | +1,538 (0.02%) |
| Config 2 hierarchical, 2 coarse + 2 fine | 8,747,722 | 9,537,487 | +9,216 (0.10%) |
| Config 3 iterative unshared, 2×2 | 8,739,018 | 9,528,783 | +512 (0.005%) |
| Config 3 shared, 2 blocks ×2 apps (compute-matched) | 6,632,138 | 7,421,903 | −24% (labelled) |
| Config 4 hybrid, 2 coarse + 2×1 fine | 8,749,260 | 9,539,025 | +10,754 (0.12%) |
| AR reference enc-dec (same widths, 4 causal decoder blocks, no length head) | 8,705,610 | 9,495,375 | −0.4% |

Breakdown of the minimal Stage-3 config (Config 1, $L_{enc}=3$):
- Embeddings and bias: 2,121,536 (24.3%).
- Encoder: 2,369,280 + 512 + 10.
- Length head: 32,896.
- Decoder: 4,213,760 + 1,024 + 1,026.
- Total: **8,740,044**.

**Matching A2(ii)/(iii):** these add $\approx$0.26M params. Their control is the same model with A2(i) and the encoder FFN widened from $d_{ff}=1024$ to $d_{ff}'$ in every encoder block, where $L_{enc}(2d+1)(d_{ff}'-1024)\approx263{,}698$. For $n=4$ that gives $d_{ff}'\approx1152$ (since $263{,}698/(4\cdot513)\approx128.5$). Alternatively, report "+params" honestly next to the result.

**Memory (CPU, about 2.5 GB free):**
- Weights: 8.7M × 4 B = 35 MB.
- Adam state: about 3× that, so ≈140 MB in total.
- Activations at 2k target tokens and 2k source tokens per batch: about 0.3–0.5 GB. The logits tensor (B·T·V·4 B) for 2k tokens is 65 MB, multiplied by $(1+K)$ when the per-branch losses are on. Gathering masked rows before the head reduces this by about half.
- Recommendation: a token budget of ≤ 4k target tokens per batch, with gradient accumulation for larger effective batches.

### 8.4 FLOPs (1 multiply-add = 2 FLOPs; one sequence; $d_{ff}=4d$)
- Encoder block: $24Sd^2+4S^2d$.
- NAR decoder block, one pass: $28Td^2+4T^2d+4TSd$ for self-attn, Q/O-cross, FFN and attention, plus $4Sd^2$ for the cross K/V. The cross K/V **depend only on $M$**: they are computed once and cached across all $I$ passes.
- Head: $2TdV$ for all positions, or $2n_tdV$ if only masked rows are projected.
- AR decoder with KV cache, total over $T$ steps: $T(28L_{dec}d^2+2dV)+L_{dec}(2T^2d+4TSd)+4L_{dec}Sd^2$.

**Key, and honest, observation.** A *single* NAR decoder pass has essentially the **same total FLOPs** as complete KV-cached AR decoding: same weights, same tokens, and about half the attention-score work. NAR's advantage is the **number of sequential steps** ($I$ vs $T$), not arithmetic. NAR with $I$ passes costs $\approx I\times$ the FLOPs of AR decoding, because the canvas changes between passes and no self-attention KV cache is possible.

Worked numbers at $S=T=32$, $L_{enc}=L_{dec}=4$, $d=256$, $V=8000$, per sequence:

| | GFLOPs | sequential steps |
|---|---|---|
| Encoder | 0.206 | 1 |
| Cross K/V cache | 0.034 | 1 |
| One NAR decoder pass (incl. head, all T rows) | 0.374 | 1 |
| NAR total, I=1 / 2 / 4 / 10 | 0.61 / 0.99 / 1.74 / 3.98 | 2 / 3 / 5 / 11 |
| AR total (enc + KV-cached dec) | 0.61 | 1 + 32 |

- At $d=256$ and $V=8000$ the **head is about 35% of a decoder pass** ($2dV$ = 4.1 MFLOP per token vs 7.3 MFLOP per token for 4 blocks). Projecting only the $n_t$ masked rows at refinement passes cuts head cost by a factor of $\approx (I+1)/(2I)$ under the linear schedule.
- Parallel branches ($K\cdot L_b=L_{dec}$) have the same FLOPs as the baseline. Hierarchical coarse blocks run on $m=T/r$ positions, so they are about $r\times$ cheaper. Configs are therefore **parameter-matched but not exactly compute-matched**, and FLOPs are reported alongside parameters.
- Attention cost: decoder self-attention is $O(T^2d)$ per pass, recomputed every pass; cross-attention is $O(TSd)$ per pass. A2(iii) adds $O(S^2n^2d)$ once.

**CPU reality (i7-1360P, AVX2, fp32, PyTorch):**
- Large GEMMs might sustain tens of GFLOP/s. AR decoding at $B=1$ is a chain of matrix–vector products, which are memory-bound and overhead-bound: roughly 0.5–2 ms of framework overhead per step for a 4-layer decoder.
- At $B=1$ and $T\approx32$, the estimate is roughly 30–60 ms for AR versus roughly 4–8 ms per NAR pass. **The break-even point is around $I\approx5$–10.**
- With **larger batches** (B ≥ 32), AR steps become GEMMs too. The FLOP ratio ($\approx I\times$) then dominates, and **AR can be as fast as or faster than NAR at $I\ge2$–3**.
- For short outputs ($T\lesssim10$), even $I=4$ may lose to AR.
- These are estimates; H10 measures the actual crossover. Claims about NAR speed must be stated as a function of $(B,T,I)$, never as a single number.

---

## 9. Pseudocode

### 9.1 Training
```
for batch (X, Y) in loader:                       # X:(B,S), Y:(B,T) gold, padded
    H = encode(X)                                 # A1 + A2 -> list H_0..H_n
    M = memory_mix(H)                             # (B,S,d)
    L_len = CE(length_head(masked_mean(M, X)), len(Y))
    # CMLM uniform masking
    n_b  ~ Uniform{1..T_b}            for each row b
    mask = random subset of size n_b  (valid positions only)
    Yin  = where(mask, MASK, Y)
    if smart_enabled and rand() < p_smart:        # optional SMART
        with no_grad: Yhat = argmax(decoder(Yin, M).fused_logits)
        Ytil = where(mask, Yhat, Y)
        mask2 = random uniform subset (size ~ U{1..T_b})
        Yin  = where(mask2, MASK, Ytil)
        loss_pos = mask2 OR (mask AND NOT mask2)  # also fix own visible errors
    else:
        loss_pos = mask
    out = decoder(Yin, M)                         # branches + fusion
    L_tok = CE_ls(out.fused_logits[loss_pos], Y[loss_pos])
    L = L_tok + λ_len*L_len
    if λ_br : L += λ_br * mean_k CE_ls(out.branch_logits[k][loss_pos], Y[loss_pos])
    if λ_bow: L += λ_bow * BOW_BCE(out.coarse, Y, r)
    if λ_bal: L += λ_bal * KL(mean(out.gate over valid pos) || uniform)
    if λ_stop: L += λ_stop * BCE(stop_head(sg(out.H), conf), err_rate(out) <= ε)
    (optional) branch dropout applied inside decoder during training
    L.backward(); clip_grad(1.0); AdamW step; inverse-sqrt warmup schedule
```

### 9.2 Inference (no AR path)
```
def generate(X, I, ℓ=1, τ=0.9):
    H = encode(X); M = memory_mix(H); cache_cross_KV(M)  # once
    cand_lengths = topk(length_head(masked_mean(M,X)), ℓ)   # (B,ℓ)
    rows = expand(B×ℓ); T̂ = cand_lengths (pad canvas to max T̂)
    Y = MASK^T̂ ; masked = all valid positions
    p = decoder(Y, M).fused_probs
    Y, c = argmax(p), max(p)                       # pass 0 = ParallelDecode
    active = rows where mean(c) < τ
    for t in 1 .. I-1:
        if active empty: break
        n_t = floor(T̂ * (I - t) / I);  if n_t == 0: break
        masked = bottom_n_t(c[active])             # per row
        Yin = Y[active] with masked := MASK
        p = decoder(Yin, M[active]).fused_probs    # head only on masked rows
        Ynew = Y[active]; Ynew[masked] = argmax(p[masked]); c[active][masked] = max(p[masked])
        done = (Ynew == Y[active]) or mean(c[active]) >= τ or stop_head(...) > 0.5
        Y[active] = Ynew; active = active minus done
    pick best length candidate per source by mean log c
    return strip_padding(Y)
```
`I=1` returns right after pass 0. That is the pure-NAR ablation, with the same weights.

---

## 10. Consistency check (inconsistencies found and resolved)

**C1. Coarse branch has no coarse labels.**
- Problem: Config 2 names a "coarse" level, but the data provide only token targets.
- Resolution: (a) by default the coarse branch is a **latent** plan, trained end to end through $\mathcal L_{tok}$ via the fine branch's cross-attention to $C$. (b) An optional self-supervised target, $\mathcal L_{bow}$, predicts the bag of target tokens in each segment $\mathcal S_j$ through the tied head. It is derived from $Y$, so no external labels are needed. It is non-autoregressive and order-free within a segment, so it does not leak an ordering.
- Diagnostic for (a): if the fine branch's cross-attention mass on the $C$ positions goes to about 0, the coarse branch is being ignored (failure mode F7).

**C2. Iterative config (K sequential branches) vs refinement iterations I: double counting.**
- Problem: both are "repeat the decoder", which raises the question of whether $K=2$, $I=4$ equals $I=8$.
- Resolution:
  - Define the **layer-application budget** $A=I\cdot K\cdot L_b$, i.e. decoder-block evaluations per sequence (for the baseline, $A=I\cdot L_{dec}$).
  - Config 3's inner steps are *continuous* (hidden states, no discretisation, no re-masking, gradients flow through all $K$). The outer $I$ steps are *discrete* (argmax, re-mask, no gradient across passes at training time).
  - These are different operators, so they are not double counted, but **compute comparisons must match $A$**.
  - With unshared weights and $K L_b=L_{dec}$, Config 3 has the **same $A$** as the baseline for a given $I$.
  - With shared weights, param-matched version (b) has $A=I K L_{dec}$, which is $K\times$ the baseline, and must be compared against a baseline with $I'=KI$ passes.
  - H8 tests continuous vs discrete iteration at equal $A$.

**C3. Length mismatch and branch fusion.**
- Problem: could branches disagree on length?
- Resolution: no. Length is predicted **once from the encoder**, before any branch runs, and every branch and the coarse level use the same canvas of length $\hat T$. Fusion is therefore always position-aligned.
- Refinement never changes length.
- In training, the gold $T$ builds the canvas, so the token loss never sees a mismatch. The length error affects only inference and is handled by the length beam, where each candidate gets its own fused canvas.
- The residual issue is that branches cannot *vote* on length. An optional extension is per-branch length heads with fused logits, but it is not included because it would make the parameter match length-head dependent.

**C4. Positional embeddings vs segment pooling.**
- Problem: mean-pooling $E[Y]+P^{tgt}$ over $r$ positions averages $r$ position vectors. Slot identity is only weakly encoded, and at pass 0 all `[MASK]` embeddings are identical, so slots would differ *only* by blurred positions.
- Resolution: add a dedicated **segment positional table $P^{seg}$ after pooling** (8,192 params). Keep $P^{tgt}$ for the fine branch.
- Padding when $r\nmid T$: pool over valid positions only (masked mean); a slot with no valid tokens is masked out of attention.
- $T_{\max}$ and $r$ fix $m_{\max}=32$, which is consistent with the table size.

**C5. Off-by-one in the refinement schedule.**
- Problem: the brief writes $Y^{(0)}=$ParallelDecode and $Y^{(t+1)}=$Refine$(Y^{(t)})$ with $n_t=T(I-t)/I$. Read literally, pass $t=0$ would re-mask $n_0=T$, i.e. everything, which duplicates ParallelDecode, and the count of passes becomes $I+1$.
- Resolution (§6): the total number of decoder passes is exactly $I$. Pass 0 is the full-mask decode, which is $n_0=T$ by the same formula, and passes $t=1..I-1$ use $n_t$. This matches Mask-Predict, and makes "$I=1$ ⇔ pure NAR" exact.

**C6. Mean-confidence stopping vs stale confidences.**
- Problem: under Mask-Predict, unmasked tokens keep the confidence from the pass that produced them, so $\bar c$ mixes probabilities computed under different contexts and can be over-optimistic.
- Resolution: accept this for the cheap rule (it is the CMLM convention) and offer a variant that recomputes all confidences at the last pass for free, since logits for all rows can be computed when the head cost is acceptable. Tune $\tau$ on dev against each variant separately.
- A related problem: the "no change" rule can fire spuriously when $n_t$ is small. The rule is applied only while $n_t\ge1$, and its effect is reported (H9).

**C7. Gate trained on all-mask states vs used on partially-unmasked states.**
- Resolution: uniform masking already exposes the gate to every mask ratio. Specialisation metrics are reported at both pass 0 and a mid pass, because specialisation may differ by mask ratio.

**C8. Per-branch accuracy requires per-branch decodability.**
- Problem: with hidden fusion and no $\mathcal L_{br}$, $\bar H^k$ is not trained to be decoded alone, so $\mathrm{acc}_k$ would be meaningless.
- Resolution: whenever branch metrics are reported, $\mathcal L_{br}$ ($\lambda_{br}>0$) is on in the trained model; the minimal Stage-3 config keeps it on. Alternatively, train linear probes post hoc, flagged as different.

**C9. Pre-LN residual scale in the A2 mixtures.**
- Problem: pre-LN residual streams grow with depth, so a softmax mix of unnormalised $H_l$ is dominated by deep layers.
- Resolution: $\mathrm{LN}_{enc}$ is applied *after* the mix, and the scale is learned via $\gamma$. A2(ii)/(iii) LN their keys and values. DLCL input mixing uses unconstrained weights, so the model can rescale.

**C10. Tied embeddings and the `[MASK]` token.**
- Problem: `[MASK]` is an input-only token, and allowing it as an output would let the model "predict mask".
- Resolution: its logit is set to $-\infty$ at the output (§5), together with `[PAD]` and `[BOS]`.

**C11. Parameter matching vs compute matching.**
- Problem: equal parameter counts do not mean equal compute (hierarchical coarse layers are cheaper; shared recurrence is more expensive).
- Resolution: the primary control is **parameter matching** (§4.1). Every result table also reports FLOPs per pass and the budget $A$, and the H-tests name which matching applies.

---

## 11. Failure modes and minimal Stage-3 version

### Failure modes (each with a detection signal)
| # | Failure | Signal | Mitigation |
|---|---|---|---|
| F1 | Token repetition / multimodality (classic NAT) | repeated n-gram rate; low $I=1$ quality | refinement; SMART; optional seq-level KD from an AR teacher (**data-side only, PI decision**; inference stays AR-free) |
| F2 | Length predictor errors | length accuracy and $|\hat T-T|$ histogram | length beam $\ell=3$; $\lambda_{len}$ tuning |
| F3 | Gate collapse | $\mathcal H_{use}\to0$ | §4.8 load-balance / branch dropout |
| F4 | Branch redundancy (no specialisation) | CKA ≈ seed-null; agree ≈ 1; oracle ≈ fused | depth-specialised memory $M^k$; branch dropout |
| F5 | Refinement oscillation / no gain | token flips per pass; BLEU vs I flat | uniform masking check; SMART; adaptive stop |
| F6 | Over-confident early stopping | stop rate high but quality drops | tune τ; recomputed confidences (C6) |
| F7 | Coarse branch ignored | cross-attn mass on C ≈ 0 | $\mathcal L_{bow}$ |
| F8 | A2(ii)/(iii) gate never opens / scalar mix stays on top layer | $\sigma$, $\rho$, $\alpha$ traces | report as a *negative result*; do not force |
| F9 | CPU OOM (2.5 GB free) | RSS | token budget ≤ 4k; gather-then-head; grad accumulation |
| F10 | "NAR is faster" claim fails on CPU | measured latency | report the (B,T,I) grid; never a single number |
| F11 | Overfitting with ~9M params on small data | train–dev gap | dropout 0.1–0.3; early stopping |

### Minimal Stage-3 config
This is the smallest model that keeps every required ingredient:
- **Encoder:** $L_{enc}=3$, pre-LN, $d=256$, $h=4$, $d_{ff}=1024$.
- **Cross-encoder:** **A2(i)** (DLCL input mix plus memory scalar mix, 10 params).
- **Decoder:** **Config 1 parallel, $K=2$ branches × $L_b=2$ blocks**, with a softmax gate and hidden-state fusion.
- **Losses:** $\mathcal L_{tok}+0.1\mathcal L_{len}+0.3\mathcal L_{br}$; no load balancing, no SMART, no stop head.
- **Canvas:** CMLM length head, $\ell=1$.
- **Refinement:** Mask-Predict with $I_{\max}=4$, plus the no-change and τ stopping rules; evaluated at $I\in\{1,4\}$.
- **Vocabulary:** $V=8000$, shared BPE.
- **Params: 8,740,044.** The matched baseline has 8,738,506.

Smaller variants (e.g. $1$-block branches or $L_{enc}=2$) are possible but would make "hierarchy" and "branch" nearly vacuous, so 2-block branches and 3 encoder blocks are the minimum recommended.

---

## 12. Falsifiable hypotheses and controlled ablations
All comparisons: same data, same BPE, same token budget and steps, 3 seeds, mean ± std. Report a quality metric (BLEU/chrF or exact match, as appropriate to the task), token accuracy, FLOPs and parameters.

| ID | Hypothesis (falsified if…) | Controlled ablation |
|---|---|---|
| H1a | Cross-depth aggregation A2(i) improves quality over the plain last-layer encoder (falsified if Δ ≤ seed std) | A2(i) vs none; everything else identical (Δparams = 10) |
| H1b | Attention-based cross-depth communication (A2(ii)/(iii)) beats A2(i) beyond what its extra parameters buy | A2(ii)/(iii) vs A2(i) with encoder $d_{ff}$ widened to equal params (§8.3) |
| H2 | K=2 parallel branches beat a single decoder at equal parameters and equal FLOPs | Config 1 (2×2) vs baseline (4 blocks), $I\in\{1,4\}$ |
| H3 | Branches specialise: cross-branch CKA < seed-null CKA, and $\bar{\mathcal H}_{tok}<1$ with $\mathcal H_{use}>0.8$ | metrics of §4.7 on Config 1 vs two seed-differing baselines |
| H4 | The learned gate matters: learned gate > fixed uniform averaging, and oracle–fused gap shrinks with load balancing/branch dropout | gate vs $g\equiv1/K$; ±$\mathcal L_{bal}$; ±branch dropout |
| H5 | Refinement helps with diminishing returns: quality(I=4) > quality(I=1), quality(I=10) − quality(I=4) < quality(I=4) − quality(I=1) | same checkpoint, I ∈ {1,2,4,10} |
| H6 | Uniform-ratio masking is what makes refinement learnable: refinement gain (I=4 vs I=1) is larger than for a model trained only on 100% masking | training-mask ablation; same evaluation |
| H7 | Hierarchical coarse planning helps longer outputs: Config 2's gain over Config 1 increases with target length | Config 2 vs Config 1, results bucketed by $T$; ±$\mathcal L_{bow}$ |
| H8 | At equal layer-application budget $A$, discrete outer refinement beats continuous inner iteration (or the reverse; either outcome is informative, and the null is "no difference") | Config 3 unshared (K=2, I) vs baseline (I) at equal $A$; Config 3 shared (b) vs baseline at $I'=2I$ |
| H9 | Adaptive stopping reduces mean passes by ≥30% at ≤0.5 BLEU (or equivalent) loss relative to fixed $I=10$ | fixed-I vs no-change rule vs τ rule vs learned stop head |
| H10 | On the i7-1360P at B=1, NAR with $I\le4$ has lower latency than a param-matched AR model for $T\ge16$; at B≥32 the advantage disappears for $I\ge3$ | wall-clock grid over B∈{1,8,32}, T buckets, I∈{1,2,4,10} vs AR reference (§8.3) |
| H11 | SMART self-correction improves quality at I≥2 but not at I=1 | ±SMART, evaluated at I∈{1,4} |
| H12 | Length beam ℓ=3 improves over ℓ=1 by more than the gain from one extra refinement pass at equal FLOPs | ℓ=3,I=k vs ℓ=1,I=3k (≈ equal decoder FLOPs) |

---

*End of draft. Open items for the PI: (1) whether sequence-level KD from an AR teacher is acceptable as a training-data step (inference remains AR-free); (2) task and metric choice, which affects H-test metrics; (3) final $V$ once the BPE is trained (the counts scale by $d+1=257$ params per vocabulary entry).*
