import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.config import NUM_SPECIALS, PAD, CEPRConfig  # noqa: E402
from src.models.architectures.cepr import CEPRNet  # noqa: E402

torch.set_num_threads(4)


def tiny_config(**kw) -> CEPRConfig:
    base = dict(vocab_size=NUM_SPECIALS + 40, d_model=32, n_heads=4, n_enc_layers=3,
                d_ff_enc=64, d_ff_dec=64, n_branches=2, blocks_per_branch=2,
                max_src_len=16, max_tgt_len=16, dropout=0.1)
    base.update(kw)
    return CEPRConfig(**base)


def make_batch(cfg: CEPRConfig, src_lens, tgt_lens, seed=0):
    """Variable-length batch: src (B,S), src_pad (B,S), tgt (B,T), tgt_len (B,)."""
    g = torch.Generator().manual_seed(seed)
    b, s, t = len(src_lens), max(src_lens), max(tgt_lens)
    src = torch.randint(NUM_SPECIALS, cfg.vocab_size, (b, s), generator=g)
    tgt = torch.randint(NUM_SPECIALS, cfg.vocab_size, (b, t), generator=g)
    src_pad = torch.arange(s)[None] >= torch.tensor(src_lens)[:, None]
    tgt_len = torch.tensor(tgt_lens)
    src = src.masked_fill(src_pad, PAD)
    tgt = tgt.masked_fill(torch.arange(t)[None] >= tgt_len[:, None], PAD)
    return src, src_pad, tgt, tgt_len


@pytest.fixture
def cfg():
    return tiny_config()


@pytest.fixture
def model(cfg):
    torch.manual_seed(0)
    return CEPRNet(cfg)
