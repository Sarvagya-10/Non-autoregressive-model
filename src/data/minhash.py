"""Deterministic MinHash + LSH over character n-grams, numpy only (methodology 2.3).

``datasketch`` is not installed and packages may not be added, so this is a small
self-contained implementation:

* shingles: the set of character n-grams (n=5) of the (already normalized) string;
  a string shorter than n contributes itself as a single shingle;
* shingle hash: ``zlib.crc32`` (stable across processes, unlike ``hash()``) mod p;
* permutations: universal hashing ``h_i(x) = (a_i x + b_i) mod p`` with the
  Mersenne prime p = 2^31 - 1 and (a_i, b_i) drawn from ``numpy.random.default_rng(seed)``.
  a_i x < 2^62, so uint64 arithmetic never overflows;
* signature: per-permutation minimum (uint32 vector of length ``num_perm``);
* LSH: ``bands`` x ``rows`` banding (default 16 x 8 for 128 permutations; the
  S-curve threshold is (1/16)^(1/8) ~ 0.71, so recall at J = 0.9 is ~ 1 - 1e-4).
"""
from __future__ import annotations

import zlib
from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np

MERSENNE_P = (1 << 31) - 1


def shingles(s: str, n: int = 5) -> frozenset[str]:
    if len(s) < n:
        return frozenset([s]) if s else frozenset()
    return frozenset(s[i:i + n] for i in range(len(s) - n + 1))


def exact_jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


class MinHasher:
    def __init__(self, num_perm: int = 128, n: int = 5, seed: int = 0):
        self.num_perm = num_perm
        self.n = n
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, MERSENNE_P, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, MERSENNE_P, size=num_perm, dtype=np.uint64)

    def signature_from_shingles(self, sh: Iterable[str]) -> np.ndarray:
        x = np.fromiter((zlib.crc32(t.encode("utf-8")) % MERSENNE_P for t in sh), dtype=np.uint64)
        if x.size == 0:
            return np.full(self.num_perm, MERSENNE_P, dtype=np.uint32)
        hv = (self.a[:, None] * x[None, :] + self.b[:, None]) % np.uint64(MERSENNE_P)
        return hv.min(axis=1).astype(np.uint32)

    def signature(self, s: str) -> np.ndarray:
        return self.signature_from_shingles(shingles(s, self.n))

    def signatures(self, strings: Sequence[str]) -> np.ndarray:
        out = np.empty((len(strings), self.num_perm), dtype=np.uint32)
        for i, s in enumerate(strings):
            out[i] = self.signature(s)
        return out


def estimate_jaccard(sig1: np.ndarray, sig2: np.ndarray) -> float:
    return float(np.mean(sig1 == sig2))


def lsh_candidates(query_sigs: np.ndarray, index_sigs: np.ndarray, bands: int = 16) -> set[tuple[int, int]]:
    """All (query_idx, index_idx) pairs sharing at least one identical LSH band."""
    num_perm = index_sigs.shape[1]
    if num_perm % bands:
        raise ValueError("num_perm must be divisible by bands")
    r = num_perm // bands
    cands: set[tuple[int, int]] = set()
    for b in range(bands):
        buckets: dict[bytes, list[int]] = defaultdict(list)
        sl = slice(b * r, (b + 1) * r)
        for j in range(index_sigs.shape[0]):
            buckets[index_sigs[j, sl].tobytes()].append(j)
        for i in range(query_sigs.shape[0]):
            hit = buckets.get(query_sigs[i, sl].tobytes())
            if hit:
                for j in hit:
                    cands.add((i, j))
    return cands


def near_duplicates(queries: Sequence[str], index: Sequence[str], hasher: MinHasher,
                    threshold: float = 0.9, bands: int = 16,
                    query_sigs: np.ndarray | None = None, index_sigs: np.ndarray | None = None):
    """Return a list of dicts ``{q, i, est, exact}`` for LSH candidates whose exact
    Jaccard (confirmation) is >= threshold. ``est`` is the MinHash estimate."""
    qs = hasher.signatures(queries) if query_sigs is None else query_sigs
    xs = hasher.signatures(index) if index_sigs is None else index_sigs
    out = []
    ish: dict[int, frozenset] = {}
    for qi, ii in sorted(lsh_candidates(qs, xs, bands)):
        est = estimate_jaccard(qs[qi], xs[ii])
        if ii not in ish:
            ish[ii] = shingles(index[ii], hasher.n)
        ex = exact_jaccard(shingles(queries[qi], hasher.n), ish[ii])
        if ex >= threshold:
            out.append({"q": qi, "i": ii, "est": est, "exact": ex})
    return out
