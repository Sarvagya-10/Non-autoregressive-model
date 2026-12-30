"""Token-error labels for disagreement/uncertainty validation (Stage-2 condition C1).

Positional single-reference labels (z_i = 1[y_hat_i != y_i]) mostly measure paraphrase
choice on multi-reference data: two human references of the same E2E MR differ at about
91% of positions (Stage-2 review MJ1). This module gives a MULTI-REFERENCE, ALIGNMENT-BASED label:

  For hypothesis h and each reference r, compute a minimum-cost token-level Levenshtein
  alignment (unit costs for substitution, insertion and deletion). Pick the reference
  by the SAME lexicographic rule used inside one alignment: fewest edits, then most
  exact matches, then lowest reference index (Stage-4 review m5). Hypothesis token i
  is labelled CORRECT (z_i = 0) iff it is aligned as an exact match in that alignment,
  otherwise an ERROR (z_i = 1: substituted or inserted).

Simplification vs TER: no block shifts. A hypothesis that reorders whole phrases
relative to every reference gets errors on the moved phrase. This is documented and
reported alongside the positional label.
Backtrace tie-break order is deterministic: match/substitute, then delete, then insert.
"""
from __future__ import annotations


def _align_labels(h: list[int], r: list[int]) -> tuple[int, int, list[int]]:
    """Minimum-edit alignment; among minimum-edit alignments, the one with the MOST exact
    matches (lexicographic cost (edits, -matches)), so a token that can be matched at no
    extra cost is never labelled an error. Remaining ties: diagonal, then delete, then insert."""
    n, m = len(h), len(r)
    INF = (10**9, 0)
    d = [[INF] * (m + 1) for _ in range(n + 1)]
    d[0][0] = (0, 0)
    for i in range(1, n + 1):
        d[i][0] = (i, 0)
    for j in range(1, m + 1):
        d[0][j] = (j, 0)
    for i in range(1, n + 1):
        hi = h[i - 1]
        for j in range(1, m + 1):
            e, mt = d[i - 1][j - 1]
            diag = (e, mt - 1) if hi == r[j - 1] else (e + 1, mt)   # (edits, -matches)
            dele = (d[i][j - 1][0] + 1, d[i][j - 1][1])
            ins = (d[i - 1][j][0] + 1, d[i - 1][j][1])
            d[i][j] = min(diag, dele, ins)
    z = [1] * n
    i, j = n, m
    while i > 0 and j > 0:
        e, mt = d[i - 1][j - 1]
        match = h[i - 1] == r[j - 1]
        diag = (e, mt - 1) if match else (e + 1, mt)
        if d[i][j] == diag:
            z[i - 1] = 0 if match else 1
            i, j = i - 1, j - 1
        elif d[i][j] == (d[i][j - 1][0] + 1, d[i][j - 1][1]):
            j -= 1                              # reference token deleted from hypothesis
        else:
            i -= 1                              # hypothesis token inserted -> error
    return d[n][m][0], -d[n][m][1], z               # (edits, matches, labels)


def multiref_error_labels(hyp: list[int], refs: list[list[int]]) -> dict:
    """Returns {"z": per-hyp-token 0/1 labels, "best_ref": index, "edits": distance,
    "ter_noshift": edits / len(best ref)}."""
    assert refs, "need at least one reference"
    best = None
    for k, r in enumerate(refs):
        e, mt, z = _align_labels(hyp, r)
        if best is None or (e, -mt) < (best[0], -best[1]):
            best = (e, mt, z, k)
    e, _, z, k = best
    return {"z": z, "best_ref": k, "edits": e, "ter_noshift": e / max(1, len(refs[k]))}


def positional_error_labels(hyp: list[int], ref: list[int]) -> list[int]:
    """Single-reference positional label (the original ARCH section 5.3 option (c))."""
    return [int(i >= len(ref) or t != ref[i]) for i, t in enumerate(hyp)]
