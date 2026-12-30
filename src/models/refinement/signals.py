"""Per-position branch signals (ARCH v0.2.1 section 6.1, decision D4).

All functions take branch log-probabilities ``logp`` of shape (K, ..., V)
(already restricted to the output vocabulary, so normally finite) and work in
log space:

    log p_bar = logsumexp_k(log p_k) - log K
    H(p)      = -sum_v p_v log p_v                       (0 * log 0 := 0)
    JSD_gen   = H(p_bar) - mean_k H(p_k) = mean_k KL(p_k || p_bar)    in [0, log K]
    kappa     = 1 - max_v p_bar(v)                        (confidence control)

Numerical safeguards (Bug C):
  * no exp/log round trip on p_bar: it is formed in log space with logsumexp;
  * ``_plogp`` masks p == 0 entries *before* multiplying, so -inf log-probs give
    0 and not NaN, in the forward pass and in the gradient;
  * JSD is computed as mean_k KL(p_k || p_bar) (a sum of non-negative terms up
    to rounding), then clamped to [0, log K]. The difference-of-entropies form
    is mathematically identical but cancels catastrophically when the branches
    agree.
  * log-probabilities are floored at LOG_FLOOR = -1e30 before use. exp(-1e30) == 0
    exactly in float32/64, so every forward value is unchanged, but log p_bar
    becomes finite (about -1e30) instead of -inf where all branches assign p = 0.
    Without the floor, logsumexp's backward computes exp(-inf - (-inf)) = NaN and
    poisons the gradient even when the incoming gradient is 0.
  * ``valid`` masks (True = real position) zero every signal at padding.
"""
from __future__ import annotations

import math

import torch

LOG_FLOOR = -1e30


def _floor(logp: torch.Tensor) -> torch.Tensor:
    return logp.clamp(min=LOG_FLOOR)


def _plogp(logp: torch.Tensor) -> torch.Tensor:
    """Elementwise p*log p with the 0*log0 = 0 convention and safe gradients."""
    p = logp.exp()
    finite = p > 0
    safe_logp = torch.where(finite, logp, torch.zeros_like(logp))
    return torch.where(finite, p * safe_logp, torch.zeros_like(logp))


def mean_logprob(logp: torch.Tensor) -> torch.Tensor:
    """log p_bar for logp (K, ..., V)."""
    k = logp.shape[0]
    return torch.logsumexp(_floor(logp), dim=0) - math.log(k)


def entropy(logp: torch.Tensor) -> torch.Tensor:
    return -_plogp(_floor(logp)).sum(-1)


def generalized_jsd(logp: torch.Tensor, logp_bar: torch.Tensor | None = None) -> torch.Tensor:
    """mean_k KL(p_k || p_bar), shape (...). Range [0, log K]."""
    k = logp.shape[0]
    logp = _floor(logp)
    if logp_bar is None:
        logp_bar = mean_logprob(logp)
    p = logp.exp()
    finite = p > 0
    diff = torch.where(finite, logp - logp_bar.unsqueeze(0), torch.zeros_like(logp))
    kl = torch.where(finite, p * diff, torch.zeros_like(logp)).sum(-1)  # (K, ...)
    return kl.mean(0).clamp(min=0.0, max=math.log(k))


def pairwise_js(logp1: torch.Tensor, logp2: torch.Tensor) -> torch.Tensor:
    """Two-distribution JS divergence: 0.5 KL(P1||M) + 0.5 KL(P2||M), M = (P1+P2)/2.
    Equals generalized_jsd for K=2 (provided for the directive's explicit form)."""
    return generalized_jsd(torch.stack([logp1, logp2], 0))


def branch_signals(logp: torch.Tensor, valid: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """All D4 signals for logp (K, ..., V). ``valid`` (...) bool; signals are 0 where invalid.

    Returns dict with: logp_bar (...,V), yhat (...) index into restricted vocab,
    conf, kappa, jsd, total_entropy (u), aleatoric (a), argmax_disagreement.
    """
    k = logp.shape[0]
    logp = _floor(logp)
    logp_bar = mean_logprob(logp)
    max_logp, yhat = logp_bar.max(-1)
    conf = max_logp.exp()
    u = entropy(logp_bar)
    a = entropy(logp).mean(0)
    jsd = generalized_jsd(logp, logp_bar)
    if k > 1:
        am = logp.argmax(-1)  # (K, ...)
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        dis = torch.stack([(am[i] != am[j]).float() for i, j in pairs], 0).mean(0)
    else:
        dis = torch.zeros_like(conf)
    out = dict(logp_bar=logp_bar, yhat=yhat, conf=conf, kappa=1.0 - conf, jsd=jsd,
               total_entropy=u, aleatoric=a, argmax_disagreement=dis)
    if valid is not None:
        for key in ("conf", "kappa", "jsd", "total_entropy", "aleatoric", "argmax_disagreement"):
            out[key] = out[key] * valid.to(out[key].dtype)
    return out
