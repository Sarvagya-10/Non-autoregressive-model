"""Record numerical behaviour of the disagreement signals and the loss (Bugs A, C).

Usage: python -m experiments.scripts.numerics_report --out experiments/reports/numerics_stage3.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from src.models.refinement.signals import branch_signals, pairwise_js
from src.training.losses import smoothed_nll


def _stats(x: torch.Tensor) -> dict:
    x = x.detach().double()
    return {"min": float(x.min()), "max": float(x.max()), "mean": float(x.mean()),
            "nan": int(torch.isnan(x).sum()), "inf": int(torch.isinf(x).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/reports/numerics_stage3.json")
    args = ap.parse_args()
    torch.manual_seed(0)
    V, N = 4090, 256
    rep = {"V_out": V, "positions": N, "log2": math.log(2), "cases": {}}
    for scale in (1.0, 5.0, 30.0, 1e4, 1e30):
        base = torch.randn(N, V) * scale
        cases = {
            "identical": (base, base.clone()),
            "nearly_identical(1e-3 noise)": (base, base + 1e-3 * torch.randn(N, V)),
            "independent": (base, torch.randn(N, V) * scale),
        }
        for name, (l1, l2) in cases.items():
            l1 = l1.clone().requires_grad_()
            lp1, lp2 = F.log_softmax(l1, -1), F.log_softmax(l2, -1)
            js = pairwise_js(lp1, lp2)
            js.sum().backward()
            sig = branch_signals(torch.stack([lp1, lp2]).detach())
            t = torch.randint(0, V, (N,))
            l3 = (torch.randn(N, V) * scale).requires_grad_()
            loss = smoothed_nll(F.log_softmax(l3, -1), t, 0.1).mean()
            loss.backward()
            rep["cases"][f"scale={scale:g}/{name}"] = {
                "jsd": _stats(js), "jsd_grad": _stats(l1.grad),
                "entropy_decomp_max_abs_err": float((sig["total_entropy"] - sig["aleatoric"] - sig["jsd"]).abs().max()),
                "kappa": _stats(sig["kappa"]),
                "smoothed_loss": float(loss), "smoothed_loss_grad": _stats(l3.grad),
            }
    # disjoint one-hot pair at extreme scale -> log 2
    l1 = torch.full((4, 50), -1e4); l1[:, 0] = 1e4
    l2 = torch.full((4, 50), -1e4); l2[:, 1] = 1e4
    rep["disjoint_onehot_jsd"] = _stats(pairwise_js(F.log_softmax(l1, -1), F.log_softmax(l2, -1)))
    naive = F.cross_entropy(torch.cat([torch.full((2, 6), float("-inf")), torch.randn(2, 20)], 1),
                            torch.tensor([7, 8]), label_smoothing=0.1)
    rep["naive_full_vocab_smoothing_with_blocked_tokens"] = float(naive)  # documents Bug A: inf
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=2))
    bad = [k for k, v in rep["cases"].items()
           if v["jsd"]["nan"] or v["jsd"]["inf"] or v["jsd_grad"]["nan"] or v["jsd_grad"]["inf"]
           or not math.isfinite(v["smoothed_loss"]) or v["smoothed_loss_grad"]["nan"]]
    print(json.dumps({"non_finite_cases": bad,
                      "disjoint_onehot_jsd_mean": rep["disjoint_onehot_jsd"]["mean"],
                      "naive_bug_A_loss": rep["naive_full_vocab_smoothing_with_blocked_tokens"]}, indent=1))


if __name__ == "__main__":
    main()
