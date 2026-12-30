"""CEPR-Net: serial encoder + A2(i) + K parallel NAR decoder branches on a
shared masked canvas (ARCH v0.2.1). Iterative refinement lives in
``src.models.refinement.refine``; the training loss in ``src.training.losses``.

Canvas conventions (Stage 3, tested in tests/test_masking.py):
  * NAR targets are EOS-free. Canvas length = T (training) or T_hat (inference),
    1 <= T_hat <= T_max. There is no EOS on the canvas, and the length is fixed
    before any branch runs.
  * Canvas positions [0, len) are valid; positions >= len are padding, hold
    token PAD and are masked as attention keys (``canvas_pad`` True = padding).
    Their outputs are computed (dense tensors) but never used: excluded from
    loss, signals, selection and output.
  * Output vocabulary at valid positions is V° = ids [NUM_SPECIALS, V): the
    head computes logits only for those ids (slicing, not -inf masking), so no
    special token, including EOS/PAD/MASK, can ever be emitted, and the loss
    never sees -inf logits.
  * Empty output is impossible by construction: T_hat is clamped to >= 1.
    Training pairs with T = 0 are rejected (assert in ``length_loss``).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.config import MASK, NUM_SPECIALS, PAD, CEPRConfig
from src.models.decoders.branch import DecoderBranch
from src.models.encoders.serial import SerialEncoder


class CEPRNet(nn.Module):
    def __init__(self, cfg: CEPRConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.embed = nn.Embedding(cfg.vocab_size, d)            # tied with output head
        self.pos_src = nn.Parameter(torch.zeros(cfg.max_src_len, d))
        self.pos_tgt = nn.Parameter(torch.zeros(cfg.max_tgt_len, d))
        self.out_bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        self.drop = nn.Dropout(cfg.dropout)
        self.encoder = SerialEncoder(d, cfg.n_heads, cfg.d_ff_enc, cfg.n_enc_layers,
                                     cfg.dropout, cfg.use_a2, cfg.a2_mix_init)
        self.length_head = nn.Linear(d, cfg.max_tgt_len)        # class j-1 <=> length j
        self.branches = nn.ModuleList(
            DecoderBranch(d, cfg.n_heads, cfg.d_ff_dec, cfg.blocks_per_branch, cfg.dropout)
            for _ in range(cfg.n_branches))
        self.reset_parameters()

    # ------------------------------------------------------------------ init
    def reset_parameters(self) -> None:
        std = self.cfg.init_std
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, std)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.embed.weight, 0.0, std)
        nn.init.normal_(self.pos_src, 0.0, std)
        nn.init.normal_(self.pos_tgt, 0.0, std)
        nn.init.zeros_(self.out_bias)

    @property
    def K(self) -> int:
        return self.cfg.n_branches

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # --------------------------------------------------------------- encoder
    def encode(self, src: torch.Tensor, src_pad: torch.Tensor):
        """src (B,S) long, src_pad (B,S) bool True=pad -> (M (B,S,d), hs list, length_logits (B,T_max))."""
        s = src.shape[1]
        assert s <= self.cfg.max_src_len, f"source length {s} > S_max"
        h0 = self.drop(self.embed(src) + self.pos_src[:s])
        mem, hs = self.encoder(h0, src_pad)
        keep = (~src_pad).unsqueeze(-1).to(mem.dtype)
        mbar = (mem * keep).sum(1) / keep.sum(1).clamp(min=1.0)
        return mem, hs, self.length_head(mbar)

    def predict_length(self, length_logits: torch.Tensor) -> torch.Tensor:
        """argmax length, clamped to [1, T_max] (ARCH section 5.2)."""
        return (length_logits.argmax(-1) + 1).clamp(1, self.cfg.max_tgt_len)

    def length_loss(self, length_logits: torch.Tensor, tgt_len: torch.Tensor) -> torch.Tensor:
        assert (tgt_len >= 1).all() and (tgt_len <= self.cfg.max_tgt_len).all(), \
            "target lengths must be in [1, T_max]"
        return F.cross_entropy(length_logits, tgt_len - 1)

    # ---------------------------------------------------------------- canvas
    def embed_canvas(self, canvas: torch.Tensor) -> torch.Tensor:
        t = canvas.shape[1]
        assert t <= self.cfg.max_tgt_len, f"canvas length {t} > T_max"
        return self.drop(self.embed(canvas) + self.pos_tgt[:t])

    @staticmethod
    def canvas_padding(lengths: torch.Tensor, t: int) -> torch.Tensor:
        """(B,) lengths -> (B,t) bool, True = padding position."""
        return torch.arange(t, device=lengths.device)[None, :] >= lengths[:, None]

    def cross_kv(self, mem: torch.Tensor):
        return [br.cross_kv(mem) for br in self.branches]

    def branch_hidden(self, canvas, canvas_pad, mem, src_pad, kv=None) -> list[torch.Tensor]:
        """Run every branch on the SAME canvas. Returns K tensors (B,T,d).
        Branches do not communicate within a pass."""
        z = self.embed_canvas(canvas)
        return [br(z, canvas_pad, mem, src_pad, kv=None if kv is None else kv[k])
                for k, br in enumerate(self.branches)]

    def head_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Restricted-vocabulary logits (..., V - NUM_SPECIALS) via the tied embedding.
        Index j corresponds to token id j + NUM_SPECIALS."""
        w = self.embed.weight[NUM_SPECIALS:]
        return F.linear(h, w, self.out_bias[NUM_SPECIALS:])

    def branch_logprobs(self, hidden: list[torch.Tensor], select: torch.Tensor) -> torch.Tensor:
        """Gather selected positions first (``select`` (B,T) bool), then the head.
        Returns (K, N, V°) log-probs over the restricted vocabulary."""
        return torch.stack([F.log_softmax(self.head_logits(h[select]), -1) for h in hidden], 0)

    # -------------------------------------------------------------- training
    def forward_train(self, src, src_pad, canvas, tgt_len, select):
        """canvas: (B,T) masked target (MASK at ``select``), tgt_len (B,), select (B,T) bool.
        Returns per-branch log-probs at selected positions (K,N,V°) and length logits."""
        mem, _, len_logits = self.encode(src, src_pad)
        canvas_pad = self.canvas_padding(tgt_len, canvas.shape[1])
        assert not (select & canvas_pad).any(), "selected positions must be valid (Bug B)"
        canvas = canvas.masked_fill(canvas_pad, PAD)
        hidden = self.branch_hidden(canvas, canvas_pad, mem, src_pad)
        return self.branch_logprobs(hidden, select), len_logits


def to_token_ids(restricted_idx: torch.Tensor) -> torch.Tensor:
    return restricted_idx + NUM_SPECIALS


def to_restricted(token_ids: torch.Tensor) -> torch.Tensor:
    assert (token_ids >= NUM_SPECIALS).all(), "targets must be non-special tokens"
    return token_ids - NUM_SPECIALS


__all__ = ["CEPRNet", "to_token_ids", "to_restricted", "MASK", "PAD"]
