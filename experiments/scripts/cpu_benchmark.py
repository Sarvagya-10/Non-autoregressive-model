"""Stage-0 CPU calibration benchmark.

Measures training throughput (tokens/s, forward+backward+AdamW step) of a
small Transformer encoder-decoder across thread counts and dtypes, so that
model and batch sizes are chosen from measurements rather than assumptions.

Usage:
    python -m experiments.scripts.cpu_benchmark --out experiments/reports/cpu_benchmark.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn


def build(d=256, heads=4, ff=1024, enc=4, dec=4, vocab=8000):
    emb = nn.Embedding(vocab, d)
    tr = nn.Transformer(d, heads, enc, dec, ff, dropout=0.1, batch_first=True, norm_first=True)
    head = nn.Linear(d, vocab)
    return nn.ModuleDict(dict(emb=emb, tr=tr, head=head))


def step(m, opt, src, tgt):
    out = m["tr"](m["emb"](src), m["emb"](tgt))
    logits = m["head"](out)
    loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


def bench(threads, batch=32, seq=32, iters=8, dtype=None):
    torch.manual_seed(0)
    torch.set_num_threads(threads)
    m = build()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    src = torch.randint(0, 8000, (batch, seq))
    tgt = torch.randint(0, 8000, (batch, seq))
    ctx = torch.autocast("cpu", dtype=dtype) if dtype else torch.autocast("cpu", enabled=False)
    with ctx:
        for _ in range(2):
            step(m, opt, src, tgt)
        t0 = time.perf_counter()
        for _ in range(iters):
            step(m, opt, src, tgt)
        dt = time.perf_counter() - t0
    toks = batch * seq * 2 * iters  # source + target tokens processed
    return {"threads": threads, "batch": batch, "seq": seq, "dtype": str(dtype or "fp32"),
            "sec_per_step": round(dt / iters, 4), "tokens_per_sec": round(toks / dt, 1),
            "params_M": round(sum(p.numel() for p in m.parameters()) / 1e6, 2)}


def _save(path, results, extra=None):
    ok = [r for r in results if "tokens_per_sec" in r and r["dtype"] == "fp32"]
    best = max(ok, key=lambda r: r["tokens_per_sec"])["threads"] if ok else None
    payload = {"best_threads": best, "runs": results}
    if extra:
        payload.update(extra)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2))  # rewritten after every run
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/reports/cpu_benchmark.json")
    ap.add_argument("--bf16", action="store_true",
                    help="also time bf16 autocast (very slow without AVX512_BF16/AMX)")
    args = ap.parse_args()
    from src.utils.env_report import collect_environment
    env = {"environment": collect_environment()}
    results = []
    for th in (4, 8, 12, 16):
        r = bench(th)
        print(r, flush=True)
        results.append(r)
        best = _save(args.out, results, env)
    if args.bf16:
        try:
            r = bench(best, iters=2, dtype=torch.bfloat16)
            r["note"] = "bf16 autocast (emulated unless AVX512_BF16/AMX)"
            print(r, flush=True)
            results.append(r)
        except Exception as e:  # record, don't hide
            results.append({"dtype": "bf16", "error": repr(e)})
        _save(args.out, results, env)


if __name__ == "__main__":
    main()
