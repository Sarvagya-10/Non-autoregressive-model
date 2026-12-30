"""Stage-4 diagnostics: generation quality, branch collapse, refinement behaviour.

All position-wise error statistics use ORACLE-LENGTH canvases (ARCH section 5.3)
against a SINGLE reference. That is valid only for single-reference data, such as
the Stage-4 tiny subsets (one reference per MR). For multi-reference E2E
evaluation, stage2 condition C1 (alignment-based, multi-reference labels) applies.
Generation quality is always reported with the PREDICTED length.
"""
from __future__ import annotations

import sacrebleu
import torch

from src.models.config import NUM_SPECIALS, PAD
from src.models.refinement.refine import generate
from src.models.refinement.signals import branch_signals


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Linear CKA between (N,d) representations (Kornblith et al. 2019)."""
    x = x.double() - x.double().mean(0)
    y = y.double() - y.double().mean(0)
    num = (x.T @ y).norm() ** 2
    den = (x.T @ x).norm() * (y.T @ y).norm()
    return float(num / den) if den > 0 else float("nan")


@torch.no_grad()
def branch_collapse_stats(model, batch) -> dict:
    """Pass-0 statistics on an all-[MASK] canvas of ORACLE length (every score fresh)."""
    model.eval()
    src, src_pad, tgt, tgt_len = batch["src"], batch["src_pad"], batch["tgt"], batch["tgt_len"]
    t = tgt.shape[1]
    canvas_pad = model.canvas_padding(tgt_len, t)
    valid = ~canvas_pad
    canvas = torch.full_like(tgt, 4).masked_fill(canvas_pad, PAD)  # 4 = MASK
    mem, _, _ = model.encode(src, src_pad)
    hidden = model.branch_hidden(canvas, canvas_pad, mem, src_pad)
    logp = model.branch_logprobs(hidden, valid)                    # (K,N,V°)
    sig = branch_signals(logp)
    gold = tgt[valid] - NUM_SPECIALS
    fused_ok = sig["yhat"] == gold
    br_pred = logp.argmax(-1)                                      # (K,N)
    br_ok = br_pred == gold[None]
    out = {
        "n_positions": int(valid.sum()),
        "jsd_mean": float(sig["jsd"].mean()), "jsd_median": float(sig["jsd"].median()),
        "jsd_max": float(sig["jsd"].max()),
        "argmax_disagreement": float(sig["argmax_disagreement"].mean()),
        "kappa_mean": float(sig["kappa"].mean()),
        "fused_acc": float(fused_ok.float().mean()),
        "branch_acc": [float(b.float().mean()) for b in br_ok],
        "oracle_acc": float(br_ok.any(0).float().mean()),
        "branch_nll": [float(-logp[k].gather(1, gold[:, None]).mean()) for k in range(logp.shape[0])],
    }
    err = ~fused_ok
    out["argmax_disagreement_on_errors"] = (float(sig["argmax_disagreement"][err].mean())
                                            if err.any() else None)
    out["jsd_mean_on_errors"] = float(sig["jsd"][err].mean()) if err.any() else None
    out["jsd_mean_on_correct"] = float(sig["jsd"][fused_ok].mean()) if fused_ok.any() else None
    if logp.shape[0] >= 2:
        h0, h1 = hidden[0][valid], hidden[1][valid]
        out["cka_branch01"] = linear_cka(h0, h1)
        both_wrong = (~br_ok[0]) & (~br_ok[1])
        out["both_wrong_rate"] = float(both_wrong.float().mean())
        out["both_wrong_same_token"] = (float((br_pred[0][both_wrong] == br_pred[1][both_wrong]).float().mean())
                                        if both_wrong.any() else None)
    return out


def decode_rows(tok, tokens: torch.Tensor, lengths: torch.Tensor) -> list[str]:
    return [tok.decode(tokens[i, :int(lengths[i])].tolist()) for i in range(tokens.shape[0])]


@torch.no_grad()
def generation_quality(model, tok, batch, refs: list[str], n_passes: int, policy: str) -> dict:
    """Predicted-length generation. refs: one reference string per row."""
    model.eval()
    r = generate(model, batch["src"], batch["src_pad"], n_passes=n_passes, policy=policy,
                 sent_ids=batch.get("sent_ids", torch.arange(batch["src"].shape[0])))
    hyps = decode_rows(tok, r.tokens, r.lengths)
    exact = sum(h == ref for h, ref in zip(hyps, refs)) / len(refs)
    tok_exact = sum(int(r.lengths[i]) == int(batch["tgt_len"][i]) and
                    torch.equal(r.tokens[i, :int(r.lengths[i])], batch["tgt"][i, :int(batch["tgt_len"][i])])
                    for i in range(len(refs))) / len(refs)
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    return {"I": n_passes, "policy": policy, "exact_match": exact, "token_exact_match": tok_exact,
            "bleu": bleu, "length_acc": float((r.lengths == batch["tgt_len"]).float().mean()),
            "length_mae": float((r.lengths - batch["tgt_len"]).abs().float().mean()),
            "mean_passes": float(r.passes.float().mean()), "hyps": hyps}


@torch.no_grad()
def refinement_trajectory(model, batch, n_passes: int, policy: str) -> list[dict]:
    """Oracle-length, single-reference per-pass diagnostics (Experiment C).

    For each pass t: selected count, token accuracy after the pass, changed tokens,
    repaired (wrong->right) and damaged (right->wrong) counts among re-predicted
    positions, sequences changed, and mean signals at selected positions.
    """
    model.eval()
    r = generate(model, batch["src"], batch["src_pad"], n_passes=n_passes, policy=policy,
                 lengths=batch["tgt_len"], record_trace=True,
                 sent_ids=batch.get("sent_ids", torch.arange(batch["src"].shape[0])))
    gold = batch["tgt"][:, :r.tokens.shape[1]]
    valid = torch.arange(r.tokens.shape[1])[None] < batch["tgt_len"][:, None]
    rows, prev = [], None
    for tr in r.trace:
        tok = tr["tokens"]
        sel = tr["selected"]
        ok = (tok == gold) & valid
        row = {"pass": tr["pass_idx"], "selected": int(sel.sum()),
               "token_acc": float(ok.sum() / valid.sum()),
               "seq_exact": float(((tok == gold) | ~valid).all(1).float().mean()),
               "jsd_selected_mean": float(tr["jsd"][sel].mean()) if sel.any() else None,
               "kappa_selected_mean": float(tr["kappa"][sel].mean()) if sel.any() else None,
               "argmax_disagreement_selected": float(tr["argmax_disagreement"][sel].mean()) if sel.any() else None}
        if prev is not None:
            was_ok = (prev == gold) & valid
            changed = (tok != prev) & sel
            row.update({
                "changed": int(changed.sum()),
                "change_rate": float(changed.sum() / sel.sum()) if sel.any() else None,
                "repaired": int((sel & ~was_ok & ok).sum()),
                "damaged": int((sel & was_ok & ~ok).sum()),
                "selected_were_wrong": int((sel & ~was_ok).sum()),
                "seqs_changed": int(changed.any(1).sum()),
            })
        rows.append(row)
        prev = tok
    return rows
