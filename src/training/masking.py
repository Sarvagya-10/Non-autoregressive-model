"""Training-time canvas masking (ARCH v0.2.1 section 7, step 2).

* ``uniform``  (CMLM / CEPR-Net): per row n ~ U{1..T_b}; a uniformly random
  n-subset of the VALID positions is replaced by [MASK]. One shared canvas for all branches.
* ``full``     (vanilla NAT): every valid position is masked.
Padding positions are never selected.
"""
from __future__ import annotations

import torch

from src.models.config import MASK, PAD


def make_canvas(tgt: torch.Tensor, tgt_len: torch.Tensor, mode: str = "uniform",
                generator: torch.Generator | None = None):
    """tgt (B,T) gold ids (PAD beyond length), tgt_len (B,). Returns (canvas, select)."""
    b, t = tgt.shape
    valid = torch.arange(t)[None, :] < tgt_len[:, None]
    if mode == "full":
        select = valid.clone()
    elif mode == "uniform":
        n = (torch.rand(b, generator=generator) * tgt_len.float()).floor().long() + 1  # U{1..T_b}
        n = torch.minimum(n, tgt_len)
        score = torch.rand(b, t, generator=generator).masked_fill(~valid, 2.0)  # invalid sort last
        ranks = score.argsort(1).argsort(1)
        select = (ranks < n[:, None]) & valid
    else:
        raise ValueError(mode)
    canvas = tgt.masked_fill(select, MASK).masked_fill(~valid, PAD)
    return canvas, select
