"""Torch datasets over processed E2E pairs, and the shared batch collate.

Batch format produced by :func:`collate` (shared with ``src.data.synthetic``):

* ``src``     (B, S) long, right-padded with ``PAD_ID = 0``; S = longest source in the batch
* ``src_pad`` (B, S) bool, **True = padding**
* ``tgt``     (B, T) long, EOS-free targets right-padded with 0; T = longest target in the batch
  (or ``pad_tgt_to`` if given)
* ``tgt_pad`` (B, T) bool, True = padding (equivalently ``arange(T) >= tgt_len[:, None]``)
* ``tgt_len`` (B,) long, number of valid target tokens; always in [1, T_max]
* ``mr_key``  list[str] of length B

Canvas conventions (ARCH 5.1/5.2): valid output positions are ``0 .. tgt_len-1``; there
is no EOS position in NAR targets (EOS-free); positions ``>= tgt_len`` are padding.
Empty targets are not allowed (length head range is 1..T_max); they are rejected.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import Dataset

from src.data.tokenizer import PAD_ID, E2ETokenizer

T_MAX = 64
S_MAX = 64


def collate(batch: Sequence[dict], pad_tgt_to: int | None = None) -> dict:
    B = len(batch)
    src_l = [len(b["src_ids"]) for b in batch]
    tgt_l = [len(b["tgt_ids"]) for b in batch]
    if min(tgt_l) < 1:
        raise ValueError("empty target in batch; targets must have length >= 1")
    S = max(src_l)
    T = max(tgt_l) if pad_tgt_to is None else pad_tgt_to
    if max(tgt_l) > T:
        raise ValueError(f"target length {max(tgt_l)} > pad_tgt_to {T}")
    src = torch.full((B, S), PAD_ID, dtype=torch.long)
    tgt = torch.full((B, T), PAD_ID, dtype=torch.long)
    for i, b in enumerate(batch):
        src[i, :src_l[i]] = torch.as_tensor(b["src_ids"], dtype=torch.long)
        tgt[i, :tgt_l[i]] = torch.as_tensor(b["tgt_ids"], dtype=torch.long)
    tgt_len = torch.tensor(tgt_l, dtype=torch.long)
    src_len = torch.tensor(src_l, dtype=torch.long)
    return {
        "src": src,
        "src_pad": torch.arange(S)[None, :] >= src_len[:, None],
        "tgt": tgt,
        "tgt_pad": torch.arange(T)[None, :] >= tgt_len[:, None],
        "tgt_len": tgt_len,
        "mr_key": [b["mr_key"] for b in batch],
    }


class PairDataset(Dataset):
    """Generic list-of-dicts dataset with ``src_ids``, ``tgt_ids``, ``mr_key`` (+ optional extras)."""

    def __init__(self, items: list[dict]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


def _subset_rank(seed: int, key: str, ref: str) -> int:
    return int(hashlib.sha1(f"cepr-subset|{seed}|{key}|{ref}".encode("utf-8")).hexdigest(), 16)


class E2EDataset(PairDataset):
    """One item per (MR, ref) row of a processed split file.

    Items: ``{"src_ids", "tgt_ids", "mr_key", "mr", "ref"}``. The training file is
    already length-filtered by ``src.data.e2e``; eval files are not (references are
    never dropped), so eval items may have ``len(tgt_ids) > 64``.
    """

    def __init__(self, split: str, tokenizer: E2ETokenizer | None = None,
                 proc_dir: str | Path | None = None, rows: list[dict] | None = None):
        from src.data import e2e

        self.split = split
        self.proc_dir = Path(proc_dir) if proc_dir else e2e.PROC_DIR
        self.tok = tokenizer or E2ETokenizer.from_file(self.proc_dir / "tokenizer.json")
        if rows is None:
            rows = e2e.read_jsonl(self.proc_dir / f"{split}.jsonl")
        self.rows = rows
        super().__init__([
            {"src_ids": self.tok.encode_src(r["mr"]), "tgt_ids": self.tok.encode_tgt(r["ref"]),
             "mr_key": r["mr_key"], "mr": r["mr"], "ref": r["ref"]}
            for r in rows
        ])

    def subset(self, n: int, seed: int = 0) -> PairDataset:
        """Deterministic tiny subset: the n rows with the smallest seeded SHA-1 rank."""
        order = sorted(range(len(self.items)),
                       key=lambda i: _subset_rank(seed, self.items[i]["mr_key"], self.items[i]["ref"]))
        return PairDataset([self.items[i] for i in order[:n]])

    def eval_view(self) -> list[dict]:
        """One entry per MR (file/hash order): ``{mr_key, mr, src_ids, refs: [str, ...]}``."""
        groups: "OrderedDict[str, dict]" = OrderedDict()
        for it in self.items:
            g = groups.get(it["mr_key"])
            if g is None:
                g = groups[it["mr_key"]] = {"mr_key": it["mr_key"], "mr": it["mr"],
                                             "src_ids": it["src_ids"], "refs": []}
            g["refs"].append(it["ref"])
        return list(groups.values())
