"""Tests for the Stage-4 diagnostics (they produce the evidence, so they need tests too)."""
import torch

from conftest import make_batch
from src.evaluation.diagnostics import branch_collapse_stats, linear_cka, refinement_trajectory


def test_linear_cka_bounds():
    torch.manual_seed(0)
    x = torch.randn(500, 16)
    assert abs(linear_cka(x, x) - 1.0) < 1e-9
    assert abs(linear_cka(x, 3.0 * x + 2.0) - 1.0) < 1e-9          # invariant to scale/shift
    q, _ = torch.linalg.qr(torch.randn(16, 16))
    assert abs(linear_cka(x, x @ q) - 1.0) < 1e-6                   # invariant to rotation
    assert linear_cka(x, torch.randn(500, 16)) < 0.1                # independent -> ~0


def _batch(cfg, seed=0):
    src, src_pad, tgt, tgt_len = make_batch(cfg, [6, 9, 4, 7], [5, 12, 3, 16], seed=seed)
    return {"src": src, "src_pad": src_pad, "tgt": tgt, "tgt_len": tgt_len}


def test_trajectory_accounting_is_consistent(model, cfg):
    """token_acc(t) - token_acc(t-1) == (repaired - damaged) / n_valid, at every pass."""
    b = _batch(cfg)
    n_valid = int(b["tgt_len"].sum())
    for policy in ("jsd", "confidence", "random"):
        rows = refinement_trajectory(model, b, 6, policy)
        assert rows[0]["selected"] == n_valid
        for prev, cur in zip(rows, rows[1:]):
            delta = cur["token_acc"] - prev["token_acc"]
            assert abs(delta - (cur["repaired"] - cur["damaged"]) / n_valid) < 1e-6
            assert cur["changed"] <= cur["selected"]
            assert cur["repaired"] <= cur["selected_were_wrong"] <= cur["selected"]


def test_collapse_stats_ranges(model, cfg):
    s = branch_collapse_stats(model, _batch(cfg, 1))
    assert s["n_positions"] == 36
    assert 0 <= s["jsd_mean"] <= torch.log(torch.tensor(2.0)).item() + 1e-6
    assert 0 <= s["argmax_disagreement"] <= 1
    assert s["oracle_acc"] >= max(s["branch_acc"]) - 1e-9
    assert -1e-9 <= s["cka_branch01"] <= 1 + 1e-9
