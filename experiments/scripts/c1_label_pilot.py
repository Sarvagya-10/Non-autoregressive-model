"""Stage-2 condition C1 pilot: positional vs multi-reference alignment error labels.

    python -m experiments.scripts.c1_label_pilot --checkpoint checkpoints/S4B_tiny128_seed0.pt

Part (a), model-free: every human reference of every val_select MR (with >= 2 refs)
is treated as a hypothesis and labelled against the OTHER references of the same MR,
(i) positionally against one other reference (the next one, cyclically) and
(ii) with the multi-reference alignment label. A human reference is a fluent, correct
realisation, so a label that flags most of its tokens as "errors" measures paraphrase
choice rather than error.

Part (b), model outputs: an S4B checkpoint (128-example overfit; it does NOT generalise)
generates for every val_select MR (I passes, predicted length). Each output token gets
both labels; we report label rates and how well the pass-0 and final per-position
signals (JSD, kappa) separate errors from correct tokens (AUROC). Score age matters
(Stage-4 review m4): pass-0 scores are all fresh; "final" scores are STALE for every
position not re-predicted in the last pass (Mask-Predict keeps old scores), so we also
report "final_fresh" = final-pass positions with age 0 only. This exercises the
pipeline only. It is not evidence about the disagreement hypothesis: the checkpoint is
a memoriser and val_select is the selection split (no test data is used).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.data.dataset import E2EDataset, collate
from src.evaluation.error_labels import multiref_error_labels, positional_error_labels
from src.models.architectures.cepr import CEPRNet
from src.models.config import CEPRConfig
from src.models.refinement.refine import generate
from src.utils.tracking import PeakRSS, RunDir, git_info


def _auroc(scores: list[float], labels: list[int]):
    if len(set(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def part_a(groups, tok) -> dict:
    pos, ali, n_tok, n_hyp, ter = 0, 0, 0, 0, []
    for g in groups:
        refs = [tok.encode_tgt(r) for r in g["refs"]]
        if len(refs) < 2:
            continue
        for k, h in enumerate(refs):
            others = refs[:k] + refs[k + 1:]
            pos += sum(positional_error_labels(h, refs[(k + 1) % len(refs)]))
            out = multiref_error_labels(h, others)
            ali += sum(out["z"])
            ter.append(out["ter_noshift"])
            n_tok += len(h)
            n_hyp += 1
    return {"n_mrs": sum(len(g["refs"]) >= 2 for g in groups), "n_hypotheses": n_hyp,
            "n_tokens": n_tok, "positional_error_rate": pos / n_tok,
            "alignment_error_rate": ali / n_tok, "mean_ter_noshift": float(np.mean(ter))}


@torch.no_grad()
def part_b(model, groups, tok, n_passes: int, policy: str, batch_size: int) -> dict:
    stats = {name: {"pos": [], "ali": [], "jsd": [], "kappa": [], "age": []}
             for name in ("pass0", "final")}
    ter, samples = [], []
    for s in range(0, len(groups), batch_size):
        gs = groups[s:s + batch_size]
        b = collate([{"src_ids": g["src_ids"], "tgt_ids": [6], "mr_key": g["mr_key"]} for g in gs])
        r = generate(model, b["src"], b["src_pad"], n_passes=n_passes, policy=policy,
                     sent_ids=torch.arange(s, s + len(gs)), record_trace=True)
        for name, tr in (("pass0", r.trace[0]), ("final", r.trace[-1])):
            for i, g in enumerate(gs):
                L = int(r.lengths[i])
                h = tr["tokens"][i, :L].tolist()
                refs = [tok.encode_tgt(x) for x in g["refs"]]
                out = multiref_error_labels(h, refs)
                d = stats[name]
                d["ali"] += out["z"]
                d["pos"] += positional_error_labels(h, refs[0])
                d["jsd"] += tr["jsd"][i, :L].tolist()
                d["kappa"] += tr["kappa"][i, :L].tolist()
                d["age"] += tr["age"][i, :L].tolist()
                if name == "final":
                    ter.append(out["ter_noshift"])
                    if len(samples) < 5:
                        samples.append({"mr": g["mr"], "hyp": tok.decode(h), "best_ref": g["refs"][out["best_ref"]],
                                        "z_alignment": out["z"]})
    res = {"I": n_passes, "policy": policy, "n_mrs": len(groups), "mean_ter_noshift_final": float(np.mean(ter)),
           "samples": samples}
    f = stats["final"]
    fresh = [i for i, a in enumerate(f["age"]) if a == 0]
    stats["final_fresh"] = {k: [v[i] for i in fresh] for k, v in f.items()}
    for name, d in stats.items():
        res[name] = {
            "score_age": {"pass0": "all fresh", "final": "mixed (stale where age > 0)",
                          "final_fresh": "fresh only (age 0 at final pass)"}[name],
            "fraction_stale": float(np.mean(np.array(d["age"]) > 0)),
            "n_tokens": len(d["ali"]),
            "positional_error_rate": float(np.mean(d["pos"])),
            "alignment_error_rate": float(np.mean(d["ali"])),
            "label_agreement": float(np.mean(np.array(d["pos"]) == np.array(d["ali"]))),
            "auroc_jsd_vs_alignment": _auroc(d["jsd"], d["ali"]),
            "auroc_kappa_vs_alignment": _auroc(d["kappa"], d["ali"]),
            "auroc_jsd_vs_positional": _auroc(d["jsd"], d["pos"]),
            "auroc_kappa_vs_positional": _auroc(d["kappa"], d["pos"]),
        }
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/S4B_tiny128_seed0.pt")
    ap.add_argument("--split", default="val_select", choices=["val_select"])   # never test
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--policy", default="jsd")
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--exp-id", default="C1_label_pilot")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    git = git_info()
    run = RunDir(a.exp_id)
    run.write_json("config.json", {**vars(a), "git": git})
    ds = E2EDataset(a.split)
    groups = ds.eval_view()
    t0 = time.time()
    with PeakRSS() as rss:
        res = {"git": git, "split": a.split, "part_a_model_free": part_a(groups, ds.tok)}
        print("part (a):", res["part_a_model_free"])
        sd = torch.load(a.checkpoint, map_location="cpu")
        vocab = sd["embed.weight"].shape[0]
        assert vocab == ds.tok.vocab_size, (vocab, ds.tok.vocab_size)
        model = CEPRNet(CEPRConfig(vocab_size=vocab))
        model.load_state_dict(sd)
        model.eval()
        res["part_b_checkpoint"] = {"checkpoint": a.checkpoint,
                                    "caveat": "128-example memoriser; pipeline exercise only, not a result",
                                    **part_b(model, groups, ds.tok, a.passes, a.policy, a.batch_size)}
    res["seconds"] = time.time() - t0
    res["peak_rss_mb"] = rss.peak / 2**20
    run.write_json("summary.json", res)
    run.close()
    for name in ("pass0", "final", "final_fresh"):
        print(f"part (b) {name}:", res["part_b_checkpoint"][name])
    print("peak RSS MB", res["peak_rss_mb"], "seconds", round(res["seconds"], 1))


if __name__ == "__main__":
    main()
