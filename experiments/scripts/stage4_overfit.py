"""Stage 4: training mechanics and tiny-dataset overfitting for CEPR-Net.

    python -m experiments.scripts.stage4_overfit --config configs/branch_a/stage4_A_single_batch.yaml

Trains the APPROVED reference CEPR-Net (ARCH v0.2.1; 6,767,177 params at V=4096,
6,702,670 at the realised E2E vocabulary V=3845 -- deviation DV1)
with the canonical loss (section 7.1) on a tiny E2E subset with ONE reference per
MR (so exact match and position-wise errors are well defined). It logs per step:
loss, per-branch losses, gradient norms (total, encoder, per branch), A2 mix
weights and throughput. Every ``eval_every`` steps it logs branch-collapse
statistics and generation quality. At the end it records generation quality for
every (I, policy), per-pass refinement trajectories, samples, peak RSS and provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time

import torch
import yaml

from src.data.dataset import E2EDataset, PairDataset, collate
from src.evaluation.diagnostics import (branch_collapse_stats, decode_rows, generation_quality,
                                        refinement_trajectory)
from src.models.architectures.cepr import CEPRNet
from src.models.config import NUM_SPECIALS, CEPRConfig
from src.models.refinement.refine import generate
from src.training.losses import cepr_loss
from src.training.masking import make_canvas
from src.utils.env_report import collect_environment
from src.utils.tracking import PeakRSS, RunDir, git_info


def one_ref_per_mr(ds: E2EDataset, n: int, seed: int) -> PairDataset:
    """n distinct MRs, one reference each, chosen by seeded SHA-1 rank (deterministic)."""
    def rank(it):
        return int(hashlib.sha1(f"stage4|{seed}|{it['mr_key']}|{it['ref']}".encode()).hexdigest(), 16)
    seen, out = set(), []
    for it in sorted(ds.items, key=rank):
        if it["mr_key"] in seen or len(it["tgt_ids"]) > 64:
            continue
        seen.add(it["mr_key"])
        out.append(it)
        if len(out) == n:
            break
    assert len(out) == n
    return PairDataset(out)


def grad_norm(params) -> float:
    g = [p.grad.detach().norm() ** 2 for p in params if p.grad is not None]
    return float(torch.stack(g).sum().sqrt()) if g else 0.0


def lr_at(step, total, base, warmup_frac):
    w = max(1, int(total * warmup_frac))
    return base * min(1.0, (step + 1) / w)  # linear warmup, then constant (overfitting run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=None, help="override (reproducibility checks)")
    ap.add_argument("--exp-suffix", default="")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.steps is not None:
        cfg["steps"] = args.steps
    exp_id = cfg["exp_id"] + args.exp_suffix
    torch.set_num_threads(cfg["threads"])
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    full_train = E2EDataset("train")
    tok = full_train.tok
    data = one_ref_per_mr(full_train, cfg["n_examples"], cfg["seed"])
    del full_train
    items = data.items
    batch_size = cfg["batch_size"]

    # Stage-3 review MJ2 / METH section 3: the model vocabulary is tied to the realised tokenizer.
    model_over = dict(cfg.get("model", {}))
    model_over.setdefault("vocab_size", tok.vocab_size)
    assert model_over["vocab_size"] == tok.vocab_size, "model V must equal tokenizer V_real"
    max_id = max(max(it["src_ids"] + it["tgt_ids"]) for it in items)
    assert max_id < tok.vocab_size, f"token id {max_id} outside V_real={tok.vocab_size}"
    mcfg = CEPRConfig(**model_over)
    model = CEPRNet(mcfg)
    n_params = model.num_parameters()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.98),
                            weight_decay=cfg["weight_decay"])
    gen = torch.Generator().manual_seed(cfg["seed"] + 1)
    run = RunDir(exp_id)
    run.write_json("config.json", {**cfg, "model_resolved": mcfg.to_dict(), "n_params": n_params,
                                   "examples": [{"mr": it["mr"], "ref": it["ref"]} for it in items]})

    full_batch = collate(items)                   # for evaluation (all examples)
    refs = [it["ref"] for it in items]
    enc_params = list(model.encoder.parameters())
    t0 = time.perf_counter()
    order = list(range(len(items)))
    pos = len(order)
    with PeakRSS() as rss:
        for step in range(cfg["steps"]):
            model.train()
            if pos + batch_size > len(order):    # reshuffle each epoch (single batch: fixed set)
                random.shuffle(order)
                pos = 0
            idx = order[pos:pos + batch_size]
            pos += batch_size
            b = collate([items[i] for i in idx])
            for g in opt.param_groups:
                g["lr"] = lr_at(step, cfg["steps"], cfg["lr"], cfg["warmup_frac"])
            ts = time.perf_counter()
            canvas, select = make_canvas(b["tgt"], b["tgt_len"], cfg["masking"], gen)
            logp, ll = model.forward_train(b["src"], b["src_pad"], canvas, b["tgt_len"], select)
            out = cepr_loss(logp, b["tgt"][select] - NUM_SPECIALS, model.length_loss(ll, b["tgt_len"]),
                            eps=cfg["label_smoothing"], lambda_len=cfg["lambda_len"])
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            row = {"step": step, "lr": opt.param_groups[0]["lr"], "loss": float(out["loss"]),
                   "token_loss": float(out["token_loss"]), "length_loss": float(out["length_loss"]),
                   "branch_losses": out["branch_losses"].tolist(),
                   "grad_norm_encoder": grad_norm(enc_params),
                   "grad_norm_branches": [grad_norm(br.parameters()) for br in model.branches],
                   "masked_tokens": int(select.sum())}
            row["grad_norm_total"] = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"]))
            finite = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            row["grads_finite"] = bool(finite)
            if not finite or not math.isfinite(row["loss"]):
                run.log(row)
                raise RuntimeError(f"non-finite loss/grad at step {step}; preserved in metrics.jsonl")
            opt.step()
            ntok = int((~b["src_pad"]).sum() + b["tgt_len"].sum())
            row["tokens_per_sec"] = ntok / (time.perf_counter() - ts)
            if model.encoder.use_a2:
                row["a2_alpha"] = model.encoder.mix_weights().tolist()
            if (step + 1) % cfg["eval_every"] == 0 or step == cfg["steps"] - 1:
                row["collapse"] = branch_collapse_stats(model, full_batch)
                for pol, ip in (("jsd", 1), ("jsd", 4)):
                    q = generation_quality(model, tok, full_batch, refs, ip, pol)
                    row[f"gen_I{ip}_{pol}"] = {k: v for k, v in q.items() if k != "hyps"}
                # Experiment C during training: refinement is only measurable while errors exist
                for pol in cfg.get("train_trajectory_policies", []):
                    row[f"traj_{pol}_I4"] = refinement_trajectory(model, full_batch, 4, pol)
                row["rss_mb"] = round(rss.proc.memory_info().rss / 2**20, 1)
                print(f"[{exp_id}] step {step + 1}: loss {row['loss']:.3f} tok {row['token_loss']:.3f} "
                      f"len {row['length_loss']:.3f} | I1 EM {row['gen_I1_jsd']['exact_match']:.3f} "
                      f"I4 EM {row['gen_I4_jsd']['exact_match']:.3f} BLEU4 {row['gen_I4_jsd']['bleu']:.1f} "
                      f"| JSD {row['collapse']['jsd_mean']:.4f} dis {row['collapse']['argmax_disagreement']:.3f} "
                      f"| {row['tokens_per_sec']:.0f} tok/s rss {row['rss_mb']} MB", flush=True)
            run.log(row)
        train_sec = time.perf_counter() - t0

        # ------------------------------------------------------------ final evaluation
        model.eval()
        final = {"generation": [], "refinement": {}}
        for pol in cfg["policies"]:
            for ip in cfg["passes"]:
                q = generation_quality(model, tok, full_batch, refs, ip, pol)
                final["generation"].append({k: v for k, v in q.items() if k != "hyps"})
            for ip in cfg["trajectory_passes"]:
                final["refinement"][f"{pol}_I{ip}"] = refinement_trajectory(model, full_batch, ip, pol)
        final["collapse"] = branch_collapse_stats(model, full_batch)
        # samples: predicted length, I=1 and I=max, jsd policy, with per-pass canvases for 4 rows
        r = generate(model, full_batch["src"][:8], full_batch["src_pad"][:8], n_passes=max(cfg["passes"]),
                     policy="jsd", record_trace=True)
        samples = []
        for i in range(8):
            L = int(r.lengths[i])
            samples.append({"mr": items[i]["mr"], "ref": items[i]["ref"],
                            "pred_len": L, "gold_len": int(full_batch["tgt_len"][i]),
                            "per_pass": [tok.decode(tr["tokens"][i, :L].tolist()) for tr in r.trace],
                            "final": decode_rows(tok, r.tokens[i:i + 1], r.lengths[i:i + 1])[0]})
        final["samples"] = samples
        # held-out sanity (val_select; NOT a result, NOT used for any decision): memorisation should not generalise much
        ho = one_ref_per_mr(E2EDataset("val_select"), cfg["heldout_n"], 0)
        hb = collate(ho.items)
        q = generation_quality(model, tok, hb, [it["ref"] for it in ho.items], 4, "jsd")
        final["heldout_sanity_I4_jsd"] = {k: v for k, v in q.items() if k != "hyps"}
        final["heldout_samples"] = [{"mr": it["mr"], "pred": h} for it, h in zip(ho.items[:4], q["hyps"][:4])]

    if cfg.get("save_checkpoint"):
        torch.save(model.state_dict(), f"checkpoints/{exp_id}.pt")
    summary = {"exp_id": exp_id, "git": git_info(), "environment": collect_environment(),
               "n_params": n_params, "n_examples": len(items), "steps": cfg["steps"],
               "train_seconds": round(train_sec, 1), "peak_rss_mb": rss.peak_mb,
               "torch_threads": cfg["threads"], **final}
    run.write_json("summary.json", summary)
    run.close()
    best = max(final["generation"], key=lambda g: g["exact_match"])
    print(json.dumps({"exp_id": exp_id, "peak_rss_mb": rss.peak_mb, "train_seconds": round(train_sec, 1),
                      "final_collapse": final["collapse"], "best_generation": best}, indent=1))


if __name__ == "__main__":
    main()
