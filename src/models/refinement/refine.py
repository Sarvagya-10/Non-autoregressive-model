"""Component 4: disagreement-guided iterative refinement (ARCH v0.2.1 sections
6.2-6.4, pseudocode section 10.2). Stage-3 scope: fixed number of passes I only.
Adaptive and learned stopping are deliberately not implemented yet.

Pass 0 predicts every valid position simultaneously from an all-[MASK] canvas.
For t = 1..I-1: n_t = floor(T_hat * (I - t) / I) positions per row are selected
by the policy, re-masked on the SHARED canvas, re-predicted by ALL branches in
one parallel forward pass, and only those positions are overwritten. Unselected
tokens and their stored scores are kept (stale scores, as in Mask-Predict).
Padding positions are never selected. The canvas length never changes, and
there is no left-to-right order anywhere: every pass is one bidirectional
forward over the whole canvas.

Policies (score: higher = re-mask first; ties -> lower confidence, then lower index):
  confidence (b): kappa = 1 - max p_bar         [Mask-Predict control]
  jsd        (c): generalised JSD between branches [tested signal]
  random     (a): uniform, seeded per (sentence index, pass)
  combined   (d): 0.5 * rank(jsd) + 0.5 * rank(kappa), within-sentence normalised ranks
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from src.models.config import MASK, NUM_SPECIALS, PAD
from src.models.refinement.signals import branch_signals

POLICIES = ("confidence", "jsd", "random", "combined")
POS_CHUNK = 512   # selected positions per head/signal chunk (memory only; see _pass_outputs)


@dataclass
class RefineResult:
    tokens: torch.Tensor            # (B,T) final token ids, PAD beyond length
    lengths: torch.Tensor           # (B,) canvas lengths used
    passes: torch.Tensor            # (B,) passes actually run per row
    trace: list[dict] = field(default_factory=list)


def _norm_rank(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Within-row normalised AVERAGE rank in [0,1] (1 = largest) over valid positions.
    Tied values get the same rank (Stage-3 review m1), so ties carry no positional
    bias; tie resolution is left to ``_select``. O(T^2) per row, T <= T_max = 64."""
    vv = valid[:, None, :] & valid[:, :, None]                   # (B, i, j) both valid
    less = ((x[:, None, :] < x[:, :, None]) & vv).sum(-1).to(x.dtype)
    equal = ((x[:, None, :] == x[:, :, None]) & vv).sum(-1).to(x.dtype)
    r = less + (equal - 1) / 2
    n_val = valid.sum(1, keepdim=True).to(x.dtype)
    return (r / (n_val - 1).clamp(min=1)).masked_fill(~valid, 0.0)


def _select(primary: torch.Tensor, kappa: torch.Tensor, valid: torch.Tensor,
            n: torch.Tensor) -> torch.Tensor:
    """Top-n per row by ``primary`` (desc), ties by kappa (desc), then lower index.
    Implemented as two stable sorts (lexicographic), so no epsilon mixing of scores."""
    neg = float("-inf")
    o1 = kappa.masked_fill(~valid, neg).argsort(dim=1, descending=True, stable=True)
    p1 = primary.masked_fill(~valid, neg).gather(1, o1)
    o2 = p1.argsort(dim=1, descending=True, stable=True)
    order = o1.gather(1, o2)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(order.shape[1]).expand_as(order).contiguous())
    return (ranks < n[:, None]) & valid


def _policy_score(policy, jsd, kappa, valid, t, seed, sent_ids):
    if policy == "confidence":
        return kappa
    if policy == "jsd":
        return jsd
    if policy == "combined":
        return 0.5 * _norm_rank(jsd, valid) + 0.5 * _norm_rank(kappa, valid)
    if policy == "random":
        rows = []
        for sid in sent_ids.tolist():
            g = torch.Generator().manual_seed(int(seed) * 1_000_003 + int(sid) * 7_919 + t)
            rows.append(torch.rand(valid.shape[1], generator=g))
        return torch.stack(rows, 0)
    raise ValueError(f"unknown policy {policy!r}; expected one of {POLICIES}")


def _pass_outputs(model, hidden: list[torch.Tensor], select: torch.Tensor,
                  chunk: int = POS_CHUNK) -> dict[str, torch.Tensor]:
    """Head + D4 signals for the selected positions, processed ``chunk`` positions
    at a time. Every signal is a per-position function of the K branch
    distributions, so chunking changes only peak memory: the (K, N, V°) log-probs
    and their (K, N, V°) intermediates are never materialised for all N at once
    (Stage-4: an unchunked N~3000 pass took RSS from ~0.4 to ~1.7 GB). Only the
    small per-position outputs used by generate() are kept.
    Returns yhat (N,), jsd (N,), kappa (N,), argmax_disagreement (N,),
    branch_argmax (K, N) -- all over restricted-vocabulary indices."""
    assert chunk >= 1
    hs = [h[select] for h in hidden]                       # K x (N, d)
    n = hs[0].shape[0]
    assert n > 0, "an active row must select at least one position"
    keys = ("yhat", "jsd", "kappa", "argmax_disagreement")
    out: dict[str, list] = {k: [] for k in keys + ("branch_argmax",)}
    for i in range(0, n, chunk):
        part = [h[i:i + chunk] for h in hs]
        all_sel = torch.ones(part[0].shape[0], dtype=torch.bool)
        logp = model.branch_logprobs(part, all_sel)        # (K, c, V°)
        sig = branch_signals(logp)
        for k in keys:
            out[k].append(sig[k])
        out["branch_argmax"].append(logp.argmax(-1))
        del logp, sig
    res = {k: torch.cat(out[k], 0) for k in keys}
    res["branch_argmax"] = torch.cat(out["branch_argmax"], 1)
    return res


@torch.no_grad()
def generate(model, src, src_pad, n_passes: int = 4, policy: str = "jsd",
             lengths: torch.Tensor | None = None, seed: int = 0,
             sent_ids: torch.Tensor | None = None, record_trace: bool = False,
             pos_chunk: int = POS_CHUNK) -> RefineResult:
    """Non-autoregressive generation with I = ``n_passes`` passes.

    lengths: optional (B,) canvas lengths (oracle-length canvases, ARCH section 5.3;
    used only for diagnostics, never for reported quality). Default: predicted T_hat.
    """
    assert not model.training, "call model.eval() before generate() (dropout must be off)"
    assert n_passes >= 1 and policy in POLICIES
    b = src.shape[0]
    if policy == "random":
        # Stage-3 review m2: random selections must not depend on batch position
        assert sent_ids is not None and sent_ids.shape == (b,), "policy 'random' requires sent_ids (B,)"
    sent_ids = torch.arange(b) if sent_ids is None else sent_ids
    mem, _, len_logits = model.encode(src, src_pad)
    fdt = mem.dtype                                        # Stage-3 review m3: no hard-coded float32
    th = model.predict_length(len_logits) if lengths is None else lengths.clone()
    assert (th >= 1).all() and (th <= model.cfg.max_tgt_len).all()
    t_max = int(th.max())
    valid = torch.arange(t_max)[None, :] < th[:, None]
    canvas_pad = ~valid
    kv = model.cross_kv(mem)                               # once; reused by every pass

    y = torch.full((b, t_max), MASK, dtype=torch.long).masked_fill(canvas_pad, PAD)
    jsd = torch.zeros(b, t_max, dtype=fdt)
    kappa = torch.ones(b, t_max, dtype=fdt)
    age = torch.zeros(b, t_max, dtype=torch.long)
    sel = valid.clone()                                   # pass 0: everything valid
    active = torch.ones(b, dtype=torch.bool)
    passes = torch.zeros(b, dtype=torch.long)
    trace: list[dict] = []

    for t in range(n_passes):
        rows = active.nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            break
        s_r = sel[rows]
        y_old = y[rows].clone()
        y_in = y_old.masked_fill(s_r, MASK)
        kv_r = [[(k[rows], v[rows]) for (k, v) in br] for br in kv]
        hidden = model.branch_hidden(y_in, canvas_pad[rows], mem[rows], src_pad[rows], kv=kv_r)
        sig = _pass_outputs(model, hidden, s_r, pos_chunk)  # per position, N = s_r.sum()

        y_new, j_new, k_new, a_new = y_old.clone(), jsd[rows].clone(), kappa[rows].clone(), age[rows] + 1
        y_new[s_r] = sig["yhat"] + NUM_SPECIALS
        j_new[s_r] = sig["jsd"]
        k_new[s_r] = sig["kappa"]
        a_new[s_r] = 0
        y[rows], jsd[rows], kappa[rows], age[rows] = y_new, j_new, k_new, a_new
        passes[rows] += 1

        if record_trace:
            changed = torch.zeros(b, t_max, dtype=torch.bool)
            changed[rows] = (y_new != y_old) & s_r & (y_old != MASK)
            selected = torch.zeros(b, t_max, dtype=torch.bool)
            selected[rows] = s_r
            br_arg = torch.full((model.K, b, t_max), -1, dtype=torch.long)
            dense = torch.full((model.K, rows.numel(), t_max), -1, dtype=torch.long)
            dense[:, s_r] = sig["branch_argmax"] + NUM_SPECIALS
            br_arg[:, rows] = dense
            arg_dis = torch.zeros(b, t_max, dtype=fdt)
            tmp = torch.zeros(rows.numel(), t_max, dtype=fdt)
            tmp[s_r] = sig["argmax_disagreement"]
            arg_dis[rows] = tmp
            trace.append(dict(pass_idx=t, active_rows=rows.clone(), selected=selected,
                              changed=changed, tokens=y.clone(), jsd=jsd.clone(),
                              kappa=kappa.clone(), age=age.clone(), branch_argmax=br_arg,
                              argmax_disagreement=arg_dis))

        if t == n_passes - 1:
            break
        n_next = (th * (n_passes - t - 1)) // n_passes    # per row (Mask-Predict linear decay)
        active = active & (n_next > 0)
        score = _policy_score(policy, jsd, kappa, valid, t + 1, seed, sent_ids)
        sel = _select(score, kappa, valid, n_next) & active[:, None]

    return RefineResult(tokens=y, lengths=th, passes=passes, trace=trace)
