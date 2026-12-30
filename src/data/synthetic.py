"""Synthetic debug tasks (methodology 1.5): copy / reverse / sort.

* 64 symbols, mapped to token ids ``6 .. 69`` so that ids 0..5 remain the six
  specials (``[PAD]=0 ... [SEP]=5``); the special ids are shared with E2E.
* Sequence lengths uniform in [4, 24]; target length = source length.
* Sizes 20,000 / 1,000 / 1,000 (train / val / test) per task, seed 0.
* val/test sequences never appear in train (exact-sequence rejection), and val
  and test are disjoint.
* Items use the same keys as ``E2EDataset`` so ``src.data.dataset.collate`` applies.
"""
from __future__ import annotations

import numpy as np

from src.data.dataset import PairDataset, collate  # noqa: F401  (re-export collate)
from src.data.tokenizer import NUM_SPECIALS

N_SYMBOLS = 64
SYMBOL_OFFSET = NUM_SPECIALS  # 6
SYMBOL_IDS = tuple(range(SYMBOL_OFFSET, SYMBOL_OFFSET + N_SYMBOLS))  # 6..69
VOCAB_SIZE = SYMBOL_OFFSET + N_SYMBOLS  # 70
MIN_LEN, MAX_LEN = 4, 24
SIZES = {"train": 20_000, "val": 1_000, "test": 1_000}
TASKS = ("copy", "reverse", "sort")
_TASK_SEED = {"copy": 0, "reverse": 1, "sort": 2}


def target_for(task: str, src: list[int]) -> list[int]:
    if task == "copy":
        return list(src)
    if task == "reverse":
        return list(reversed(src))
    if task == "sort":
        return sorted(src)
    raise ValueError(f"unknown task {task!r}")


def generate(task: str, seed: int = 0, sizes: dict | None = None,
             min_len: int = MIN_LEN, max_len: int = MAX_LEN) -> dict[str, list[dict]]:
    """Return {split: [item, ...]} with items {src_ids, tgt_ids, mr_key}."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}")
    sizes = sizes or SIZES
    rng = np.random.default_rng([seed, _TASK_SEED[task]])
    seen: set[tuple[int, ...]] = set()
    out: dict[str, list[dict]] = {}
    for split in ("train", "val", "test"):
        items: list[dict] = []
        while len(items) < sizes[split]:
            n = int(rng.integers(min_len, max_len + 1))
            src = tuple(int(x) for x in rng.integers(SYMBOL_OFFSET, SYMBOL_OFFSET + N_SYMBOLS, size=n))
            if split != "train" and src in seen:
                continue
            seen.add(src)
            items.append({"src_ids": list(src), "tgt_ids": target_for(task, list(src)),
                          "mr_key": f"{task}:{split}:{len(items)}"})
        out[split] = items
    return out


class SyntheticDataset(PairDataset):
    def __init__(self, task: str, split: str, seed: int = 0, sizes: dict | None = None):
        self.task, self.split = task, split
        super().__init__(generate(task, seed, sizes)[split])

    def subset(self, n: int, seed: int = 0) -> PairDataset:
        idx = np.random.default_rng(seed).permutation(len(self.items))[:n]
        return PairDataset([self.items[int(i)] for i in sorted(idx)])
