"""Joint byte-level BPE tokenizer (methodology section 3, ARCH section 5.1).

Conventions (binding for every model):

* Six specials with fixed ids: ``[PAD]=0 [UNK]=1 [BOS]=2 [EOS]=3 [MASK]=4 [SEP]=5``.
  The model code relies on ids 0..5 being exactly these, so this is asserted on
  every train and load.
* ``encode_src`` / ``encode_tgt`` add **no** BOS/EOS. NAR targets are EOS-free
  (ARCH 5.1); an AR model adds ``[BOS]``/``[EOS]`` itself.
* ``decode`` skips specials and strips whitespace (methodology section 3).
"""
from __future__ import annotations

import hashlib
import unicodedata
import re
from pathlib import Path
from typing import Iterable, Sequence

SPECIAL_TOKENS: tuple[str, ...] = ("[PAD]", "[UNK]", "[BOS]", "[EOS]", "[MASK]", "[SEP]")
PAD_ID, UNK_ID, BOS_ID, EOS_ID, MASK_ID, SEP_ID = range(6)
NUM_SPECIALS = len(SPECIAL_TOKENS)

VOCAB_SIZE = 4096
MIN_FREQUENCY = 2

_WS = re.compile(r"\s+")


def normalize_text(s: str) -> str:
    """NFKC, strip, collapse whitespace. Case and punctuation are kept (meth. 1.4 step 1)."""
    return _WS.sub(" ", unicodedata.normalize("NFKC", s)).strip()


def assert_specials(tok) -> None:
    """Assert that the six specials occupy ids 0..5 in the documented order."""
    for i, t in enumerate(SPECIAL_TOKENS):
        got = tok.token_to_id(t)
        if got != i:
            raise AssertionError(f"special token {t!r} has id {got}, expected {i}")


def train_tokenizer(texts: Iterable[str], vocab_size: int = VOCAB_SIZE,
                    min_frequency: int = MIN_FREQUENCY):
    """Train the joint byte-level BPE on an iterator of strings (caller fixes the order)."""
    from tokenizers import ByteLevelBPETokenizer

    bpe = ByteLevelBPETokenizer(add_prefix_space=True)
    bpe.train_from_iterator(
        texts,
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(SPECIAL_TOKENS),
        show_progress=False,
    )
    assert_specials(bpe)
    return bpe


class E2ETokenizer:
    """Thin wrapper around a saved ``tokenizers`` JSON file."""

    def __init__(self, tok):
        assert_specials(tok)
        self._tok = tok

    @classmethod
    def from_file(cls, path: str | Path) -> "E2ETokenizer":
        from tokenizers import Tokenizer

        return cls(Tokenizer.from_file(str(path)))

    @property
    def vocab_size(self) -> int:
        """Realised vocabulary size V_real (specials included)."""
        return self._tok.get_vocab_size(with_added_tokens=True)

    def token_to_id(self, t: str):
        return self._tok.token_to_id(t)

    def _encode(self, s: str) -> list[int]:
        return list(self._tok.encode(normalize_text(s), add_special_tokens=False).ids)

    def encode_src(self, s: str) -> list[int]:
        return self._encode(s)

    def encode_tgt(self, s: str) -> list[int]:
        """EOS-free, BOS-free target ids (ARCH 5.1)."""
        return self._encode(s)

    def decode(self, ids: Sequence[int]) -> str:
        ids = [int(i) for i in ids]
        # Stage-3 review MJ2: an id outside the realised vocabulary is a model/tokenizer
        # mismatch and must fail loudly, not decode silently to ''.
        bad = [i for i in ids if i < 0 or i >= self.vocab_size]
        if bad:
            raise ValueError(f"token ids outside the tokenizer vocabulary (V_real={self.vocab_size}): {bad[:5]}")
        return self._tok.decode(ids, skip_special_tokens=True).strip()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
