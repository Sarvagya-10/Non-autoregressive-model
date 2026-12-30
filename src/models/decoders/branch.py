"""Component 3: one decoder branch = L_b pre-LN NAR decoder blocks + own final LN
(ARCH v0.2.1 sections 4.1-4.2).

Block:  z += SelfAttn(LN z; canvas padding)   -- bidirectional, NO causal mask
        z += CrossAttn(LN z, M; source padding)
        z += FFN(LN z)

Branches never share block weights. Each is a separate module instance, so
they get independent initialisation and independent dropout masks (the default
diversity source, ARCH section 6.7).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.attention.mha import FeedForward, MultiHeadAttention


class DecoderBlock(nn.Module):
    def __init__(self, d: int, h: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln_s = nn.LayerNorm(d)
        self.self_attn = MultiHeadAttention(d, h, dropout)
        self.ln_c = nn.LayerNorm(d)
        self.cross_attn = MultiHeadAttention(d, h, dropout)
        self.ln_f = nn.LayerNorm(d)
        self.ffn = FeedForward(d, d_ff)
        self.drop = nn.Dropout(dropout)

    def forward(self, z, canvas_pad, mem, src_pad, kv=None):
        y = self.ln_s(z)
        z = z + self.drop(self.self_attn(y, y, canvas_pad))
        z = z + self.drop(self.cross_attn(self.ln_c(z), mem, src_pad, kv=kv))
        return z + self.drop(self.ffn(self.ln_f(z)))


class DecoderBranch(nn.Module):
    def __init__(self, d: int, h: int, d_ff: int, n_blocks: int, dropout: float):
        super().__init__()
        self.blocks = nn.ModuleList(DecoderBlock(d, h, d_ff, dropout) for _ in range(n_blocks))
        self.ln = nn.LayerNorm(d)

    def cross_kv(self, mem: torch.Tensor):
        """Per-block cross-attention K/V for a fixed memory; computed once per
        sentence and reused by every refinement pass (ARCH section 9)."""
        return [blk.cross_attn.project_kv(mem) for blk in self.blocks]

    def forward(self, z, canvas_pad, mem, src_pad, kv=None):
        for i, blk in enumerate(self.blocks):
            z = blk(z, canvas_pad, mem, src_pad, kv=None if kv is None else kv[i])
        return self.ln(z)
