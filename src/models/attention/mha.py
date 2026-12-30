"""Multi-head attention with an explicit key-padding convention and optional
precomputed (cached) keys/values for cross-attention.

Parameter count equals torch.nn.MultiheadAttention (4d^2 + 4d), so the counts
in ARCH section 8 (which were derived with torch.nn modules) are preserved.

Padding convention used everywhere in this repo: ``key_pad`` is a bool tensor
of shape (B, S_k) with True = padding (must be ignored).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d, self.h, self.dh = d_model, n_heads, d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.kv = nn.Linear(d_model, 2 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.attn_dropout = dropout

    def _split(self, x: torch.Tensor) -> torch.Tensor:  # (B,L,d) -> (B,h,L,dh)
        b, l, _ = x.shape
        return x.view(b, l, self.h, self.dh).transpose(1, 2)

    def project_kv(self, mem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys/values for ``mem`` (B,S,d) -> two (B,h,S,dh) tensors. Cacheable."""
        k, v = self.kv(mem).chunk(2, dim=-1)
        return self._split(k), self._split(v)

    def forward(self, x: torch.Tensor, mem: torch.Tensor | None, key_pad: torch.Tensor,
                kv: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        """x: (B,T,d) queries; mem: (B,S,d) keys/values source (ignored if kv given);
        key_pad: (B,S) True = padding."""
        q = self._split(self.q(x))
        k, v = kv if kv is not None else self.project_kv(mem)
        # bool attn_mask for SDPA: True = may attend. Shape (B,1,1,S) broadcasts over heads/queries.
        allow = ~key_pad[:, None, None, :]
        o = F.scaled_dot_product_attention(
            q, k, v, attn_mask=allow,
            dropout_p=self.attn_dropout if self.training else 0.0)
        b, _, t, _ = o.shape
        return self.out(o.transpose(1, 2).reshape(b, t, self.d))


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.gelu(self.w1(x)))
