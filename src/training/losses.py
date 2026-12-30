"""Canonical training loss (ARCH v0.2.1 section 7.1).

    L   = sum_k w_k L_k + lambda_len * L_len,      w_k = 1/K, eps = 0.1, lambda_len = 0.1
    L_k = mean over masked valid tokens of  -sum_{v in V°} q_ls(v|y) log p_k(v)
    q_ls(v|y) = (1-eps) 1[v=y] + eps/|V°|

Bug A (label smoothing x blocked tokens = inf loss) cannot occur here: the
model's head emits logits ONLY for V° (sliced, not masked), so every
log-probability in the smoothing sum is finite, and smoothing mass goes only to
permitted tokens. Specials (PAD, EOS, MASK, ...) are not in V°, so they can be
neither targets nor smoothing recipients. Padding positions never reach the
loss: callers pass log-probs gathered at selected *valid* positions only.
"""
from __future__ import annotations

import torch


def smoothed_nll(logp: torch.Tensor, target: torch.Tensor, eps: float) -> torch.Tensor:
    """logp (N, V°) restricted log-probs, target (N,) in [0, V°). Returns (N,) per-token loss."""
    assert logp.dim() == 2 and target.shape == logp.shape[:1]
    assert (target >= 0).all() and (target < logp.shape[1]).all(), "target outside V°"
    nll = -logp.gather(1, target[:, None]).squeeze(1)
    smooth = -logp.mean(1)  # = -sum_v (1/|V°|) log p_v
    return (1.0 - eps) * nll + eps * smooth


def cepr_loss(branch_logp: torch.Tensor, target: torch.Tensor, len_loss: torch.Tensor,
              eps: float = 0.1, lambda_len: float = 0.1) -> dict[str, torch.Tensor]:
    """branch_logp (K, N, V°); target (N,) restricted ids. Token-level mean over the batch."""
    k = branch_logp.shape[0]
    per_branch = torch.stack([smoothed_nll(branch_logp[i], target, eps).mean() for i in range(k)])
    tok = per_branch.mean()  # w_k = 1/K
    total = tok + lambda_len * len_loss
    return dict(loss=total, token_loss=tok, branch_losses=per_branch, length_loss=len_loss)
