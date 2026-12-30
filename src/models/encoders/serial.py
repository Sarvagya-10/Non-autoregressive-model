"""Component 1 (serial pre-LN encoder) and Component 2 (A2(i) learned depth
aggregation), ARCH v0.2.1 sections 2 and 3.1.

    H_0 = Dropout(E[X] + P_src)
    x_1 = H_0;  x_l = sum_{k<l} a_{l,k} H_k   (l >= 2, a_{l,k} init = 1[k = l-1])
    H_l = Block_l(x_l)
    M   = LN_enc( sum_{l=0..n} softmax(s)_l H_l ),   s init = (0,...,0,4)

Without A2 (ablation A): x_l = H_{l-1}, M = LN_enc(H_n).
A2(i) adds (n+1) + (n(n+1)/2 - 1) parameters: 9 for n = 3.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.attention.mha import FeedForward, MultiHeadAttention


class EncoderBlock(nn.Module):
    def __init__(self, d: int, h: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln_a = nn.LayerNorm(d)
        self.attn = MultiHeadAttention(d, h, dropout)
        self.ln_f = nn.LayerNorm(d)
        self.ffn = FeedForward(d, d_ff)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_pad: torch.Tensor) -> torch.Tensor:
        y = self.ln_a(x)
        u = x + self.drop(self.attn(y, y, src_pad))
        return u + self.drop(self.ffn(self.ln_f(u)))


class SerialEncoder(nn.Module):
    def __init__(self, d: int, h: int, d_ff: int, n_layers: int, dropout: float,
                 use_a2: bool, mix_init: float = 4.0):
        super().__init__()
        self.n, self.use_a2 = n_layers, use_a2
        self.blocks = nn.ModuleList(EncoderBlock(d, h, d_ff, dropout) for _ in range(n_layers))
        self.ln_enc = nn.LayerNorm(d)
        if use_a2:
            # a_l for block l = 2..n (1-indexed): weights over H_0..H_{l-1}, one-hot init on H_{l-1}.
            self.a = nn.ParameterList()
            for l in range(2, n_layers + 1):
                w = torch.zeros(l)
                w[l - 1] = 1.0
                self.a.append(nn.Parameter(w))
            s = torch.zeros(n_layers + 1)
            s[-1] = mix_init
            self.s = nn.Parameter(s)

    def mix_weights(self) -> torch.Tensor | None:
        return torch.softmax(self.s, dim=0) if self.use_a2 else None

    def forward(self, h0: torch.Tensor, src_pad: torch.Tensor):
        """h0: (B,S,d) embedded source (after dropout). Returns (M, [H_0..H_n])."""
        hs = [h0]
        for l, block in enumerate(self.blocks, start=1):
            if self.use_a2 and l >= 2:
                w = self.a[l - 2]                          # (l,)
                x = torch.einsum("k,kbsd->bsd", w, torch.stack(hs[:l], 0))
            else:
                x = hs[-1]
            hs.append(block(x, src_pad))
        if self.use_a2:
            alpha = torch.softmax(self.s, dim=0)
            m = torch.einsum("k,kbsd->bsd", alpha, torch.stack(hs, 0))
        else:
            m = hs[-1]
        return self.ln_enc(m), hs
