"""Model configuration for CEPR-Net and its matched NAR relatives.

One config class covers every NAR model of ARCH v0.2.1 section 8.3:

| model                    | use_a2 | K | L_b | d_ff_dec |
|--------------------------|--------|---|-----|----------|
| CEPR-Net reference (R-M) | True   | 2 | 2   | 768      |
| A: no cross-encoder      | False  | 2 | 2   | 768      |
| C: single decoder        | True   | 1 | 4   | 768      |
| H: K=4x1                 | True   | 4 | 1   | 768      |
| H: K=3x1                 | True   | 3 | 1   | 1367     |
| Vanilla NAT/Mask-Predict | False  | 1 | 4   | 768      |

Vanilla NAT and Mask-Predict differ only in training masking and in the
number of decoding passes, not in architecture.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

# Special-token convention (ARCH section 5.1, METH section 3): ids 0..5, contiguous.
PAD, UNK, BOS, EOS, MASK, SEP = 0, 1, 2, 3, 4, 5
NUM_SPECIALS = 6  # the restricted output vocabulary V° is ids [NUM_SPECIALS, V)


@dataclass
class CEPRConfig:
    vocab_size: int = 4096
    d_model: int = 256
    n_heads: int = 4
    n_enc_layers: int = 3
    d_ff_enc: int = 768
    d_ff_dec: int = 768
    n_branches: int = 2          # K
    blocks_per_branch: int = 2   # L_b
    use_a2: bool = True          # A2(i) learned depth aggregation
    max_src_len: int = 64        # S_max
    max_tgt_len: int = 64        # T_max (also the number of length classes)
    dropout: float = 0.1
    init_std: float = 0.02
    a2_mix_init: float = 4.0     # s init = (0, ..., 0, 4)  (ARCH section 3.1)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def out_vocab(self) -> int:
        return self.vocab_size - NUM_SPECIALS


def reference_config(**overrides) -> CEPRConfig:
    """The approved reference CEPR-Net (6,767,177 params at V=4096)."""
    return CEPRConfig(**overrides)
