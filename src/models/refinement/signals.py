"""Per-position branch signals (ARCH v0.2.1 section 6.1, decision D4).

All functions take branch log-probabilities ``logp`` of shape (K, ..., V)
(already restricted to the output vocabulary, so normally finite):

    log p_bar = logsumexp_k(log p_k) - log K
    H(p)      = -sum_v p_v log p_v                       (0 * log 0 := 0)
    JSD_gen   = mean_k KL(p_k || p_bar)  ( = H(p_bar) - mean_k H(p_k) )   in [0, log K]
    kappa     = 1 - max_v p_bar(v) = sum_{v != argmax} p_bar(v)  (confidence control)

Numerical safeguards (Bug C, and Stage-3 review MJ1 / m5):
  * JSD uses the RELATIVE form (Stage-3 review MJ1):
        KL(p_k || p_bar) = -sum_v p_k(v) * log mean_j exp(logp_j(v) - logp_k(v)).
    The inner log-mean is log1p(mean_j expm1(delta)) when max_j |delta| < 1, and
    logsumexp(delta) - log K otherwise. Identical branches give delta == 0 exactly,
    so JSD == 0 EXACTLY. Branch collapse therefore shows up as exact zeros, and the
    JSD policy falls back to its confidence tie-break instead of ranking rounding
    noise. Small real disagreements keep full relative precision (the absolute form
    H(p_bar) - mean H loses them to cancellation).
  * kappa is computed as exp(logsumexp of the non-argmax entries of log p_bar), not
    1 - max p, so it keeps resolution when the top probability rounds to 1.
  * log-probabilities are floored at LOG_FLOOR = -1e30. exp(-1e30) == 0 exactly, so
    every forward value is unchanged, but where all branches assign p = 0, log p_bar
    is finite instead of -inf. Without the floor, logsumexp's backward computes
    exp(-inf - (-inf)) = NaN even under a zero incoming gradient.
  * p == 0 entries are masked before multiplying (0 log 0 = 0, NaN-free gradients).
  * Memory: JSD is computed one branch at a time and in chunks of positions, so peak
    memory is O(K * chunk * V), not O(K^2 * N * V).
  * ``valid`` masks (True = real position) zero every signal at padding.
"""
from __future__ import annotations

import math

import torch

LOG_FLOOR = -1e30
_CHUNK = 512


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


def _jsd_flat(logp: torch.Tensor) -> torch.Tensor:
    """logp (K, N, V) floored -> (N,) generalised JSD, relative form."""
    k = logp.shape[0]
    kl_sum = torch.zeros(logp.shape[1], dtype=logp.dtype, device=logp.device)
    for i in range(k):
        delta = logp - logp[i:i + 1]                         # (K,N,V): logp_j - logp_i
        small = delta.abs().amax(0) < 1.0                    # (N,V)
        lm_small = torch.log1p(torch.expm1(delta.clamp(max=1.0)).mean(0))
        lm_big = torch.logsumexp(delta, 0) - math.log(k)
        lm = torch.where(small, lm_small, lm_big)            # log(p_bar / p_i)
        p = logp[i].exp()
        safe_lm = torch.where(p > 0, lm, torch.zeros_like(lm))
        kl_sum = kl_sum + torch.where(p > 0, -p * safe_lm, torch.zeros_like(p)).sum(-1)
    return (kl_sum / k).clamp(min=0.0, max=math.log(k))


def generalized_jsd(logp: torch.Tensor, logp_bar: torch.Tensor | None = None) -> torch.Tensor:
    """mean_k KL(p_k || p_bar), shape (...). Range [0, log K]; exactly 0 for identical branches.
    ``logp_bar`` is accepted for API compatibility and is not needed by the relative form."""
    del logp_bar
    k, v = logp.shape[0], logp.shape[-1]
    lead = logp.shape[1:-1]
    flat = _floor(logp).reshape(k, -1, v)
    if flat.shape[1] == 0:
        return flat.new_zeros(lead)
    parts = [_jsd_flat(flat[:, s:s + _CHUNK]) for s in range(0, flat.shape[1], _CHUNK)]
    return torch.cat(parts).reshape(lead)


def pairwise_js(logp1: torch.Tensor, logp2: torch.Tensor) -> torch.Tensor:
    """Two-distribution JS divergence: 0.5 KL(P1||M) + 0.5 KL(P2||M), M = (P1+P2)/2.
    Equals generalized_jsd for K=2 (provided for the directive's explicit form)."""
    return generalized_jsd(torch.stack([logp1, logp2], 0))


def _kappa(logp_bar: torch.Tensor, yhat: torch.Tensor) -> torch.Tensor:
    """sum of p_bar over every token except the argmax, computed in log space."""
    others = logp_bar.scatter(-1, yhat.unsqueeze(-1), float("-inf"))
    if others.shape[-1] == 0 or logp_bar.shape[-1] == 1:
        return torch.zeros_like(yhat, dtype=logp_bar.dtype)
    return torch.logsumexp(others, -1).exp()


def branch_signals(logp: torch.Tensor, valid: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """All D4 signals for logp (K, ..., V). ``valid`` (...) bool; signals are 0 where invalid.

    Returns dict with: logp_bar (...,V), yhat (...) index into restricted vocab,
    conf, kappa, jsd, total_entropy (u), aleatoric (a), argmax_disagreement.
    """
    assert not torch.isnan(logp).any() and not torch.isposinf(logp).any(), \
        "branch log-probabilities must not contain NaN or +inf (Stage-3 review m6)"
    k = logp.shape[0]
    logp = _floor(logp)
    logp_bar = mean_logprob(logp)
    max_logp, yhat = logp_bar.max(-1)
    kappa = _kappa(logp_bar, yhat)
    conf = max_logp.exp()
    u = entropy(logp_bar)
    a = entropy(logp).mean(0)
    jsd = generalized_jsd(logp)
    if k > 1:
        am = logp.argmax(-1)  # (K, ...)
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        dis = torch.stack([(am[i] != am[j]).to(logp.dtype) for i, j in pairs], 0).mean(0)
    else:
        dis = torch.zeros_like(conf)
    out = dict(logp_bar=logp_bar, yhat=yhat, conf=conf, kappa=kappa, jsd=jsd,
               total_entropy=u, aleatoric=a, argmax_disagreement=dis)
    if valid is not None:
        for key in ("conf", "kappa", "jsd", "total_entropy", "aleatoric", "argmax_disagreement"):
            out[key] = out[key] * valid.to(out[key].dtype)
    return out
