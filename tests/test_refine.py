"""Refinement tests: simultaneous updates, schedule, preservation of unselected
positions, selection policies, no autoregressive dependence, K/V caching, determinism."""
import torch

from conftest import make_batch
from src.models.config import MASK, NUM_SPECIALS
from src.models.refinement.refine import _select, generate
from src.training.masking import make_canvas


def _count_branch_calls(model):
    calls = {"n": 0, "rows": []}

    def hook(_mod, args, _out):
        calls["n"] += 1
        calls["rows"].append(args[0].shape[0])
    handles = [br.register_forward_hook(hook) for br in model.branches]
    return calls, handles


@torch.no_grad()
def test_each_pass_is_one_parallel_forward_per_branch(model, cfg):
    model.eval()
    src, src_pad, _, _ = make_batch(cfg, [5, 9, 7], [1, 1, 1])
    lengths = torch.tensor([12, 16, 9])
    for passes in (1, 2, 4, 8):
        calls, handles = _count_branch_calls(model)
        r = generate(model, src, src_pad, n_passes=passes, lengths=lengths, record_trace=True)
        for h in handles:
            h.remove()
        # number of decoder calls is set by I and K, NOT by output length (no per-token loop)
        assert calls["n"] == cfg.n_branches * int(r.passes.max())
        assert int(r.passes.max()) <= passes
        # pass 0 predicts every valid position at once
        assert torch.equal(r.trace[0]["selected"].sum(1), lengths)


@torch.no_grad()
def test_schedule_matches_mask_predict_linear_decay(model, cfg):
    model.eval()
    src, src_pad, _, _ = make_batch(cfg, [6, 6, 6], [1, 1, 1])
    lengths = torch.tensor([16, 7, 3])
    I = 4
    r = generate(model, src, src_pad, n_passes=I, lengths=lengths, record_trace=True)
    for tr in r.trace:
        t = tr["pass_idx"]
        expected = lengths if t == 0 else (lengths * (I - t)) // I
        got = tr["selected"].sum(1)
        active = torch.zeros(3, dtype=torch.bool)
        active[tr["active_rows"]] = True
        assert torch.equal(got[active], expected[active])
    # row with T=3: n_1 = floor(3*3/4)=2, n_2 = floor(3*2/4)=1, n_3 = floor(3/4)=0 -> stops after 3 passes
    assert r.passes.tolist() == [4, 4, 3]


@torch.no_grad()
def test_unselected_positions_are_preserved(model, cfg):
    model.eval()
    src, src_pad, _, _ = make_batch(cfg, [8, 4], [1, 1], seed=4)
    r = generate(model, src, src_pad, n_passes=6, policy="jsd",
                 lengths=torch.tensor([14, 10]), record_trace=True)
    for prev, cur in zip(r.trace, r.trace[1:]):
        keep = ~cur["selected"]
        assert torch.equal(prev["tokens"][keep], cur["tokens"][keep])
        assert torch.equal(prev["jsd"][keep], cur["jsd"][keep])      # stale scores kept
        assert torch.equal(prev["kappa"][keep], cur["kappa"][keep])
    assert (r.tokens != MASK).all()


@torch.no_grad()
def test_multiple_positions_updated_simultaneously(model, cfg):
    model.eval()
    src, src_pad, _, _ = make_batch(cfg, [6], [1])
    r = generate(model, src, src_pad, n_passes=4, lengths=torch.tensor([16]), record_trace=True)
    assert [int(t["selected"].sum()) for t in r.trace] == [16, 12, 8, 4]


@torch.no_grad()
def test_decoder_is_bidirectional_not_causal(model, cfg):
    """Output at position 0 must depend on the canvas token at the LAST position.
    A left-to-right (causal) decoder would make it independent."""
    model.eval()
    src, src_pad, _, _ = make_batch(cfg, [6], [1])
    mem, _, _ = model.encode(src, src_pad)
    lengths = torch.tensor([10])
    pad = model.canvas_padding(lengths, 10)
    canvas = torch.full((1, 10), MASK)
    h1 = model.branch_hidden(canvas, pad, mem, src_pad)
    canvas2 = canvas.clone()
    canvas2[0, 9] = NUM_SPECIALS + 3
    h2 = model.branch_hidden(canvas2, pad, mem, src_pad)
    for a, b in zip(h1, h2):
        assert (a[0, 0] - b[0, 0]).abs().max() > 1e-6


def test_select_ranks_and_tie_breaks():
    valid = torch.tensor([[True, True, True, True, False]])
    primary = torch.tensor([[0.5, 0.9, 0.5, 0.1, 99.0]])  # padding holds the largest score
    kappa = torch.tensor([[0.2, 0.0, 0.7, 0.3, 1.0]])
    sel = _select(primary, kappa, valid, torch.tensor([2]))
    # top primary = idx1 (0.9); tie at 0.5 between idx0, idx2 -> higher kappa (idx2) wins; padding never
    assert sel.tolist() == [[False, True, True, False, False]]
    # full tie -> kappa, then lower index
    sel = _select(torch.zeros(1, 5), torch.tensor([[0.1, 0.1, 0.5, 0.1, 0.0]]), valid, torch.tensor([3]))
    assert sel.tolist() == [[True, True, True, False, False]]
    assert not _select(primary, kappa, valid, torch.tensor([0])).any()
    assert _select(primary, kappa, valid, torch.tensor([10])).sum() == 4  # capped by valid


@torch.no_grad()
def test_jsd_policy_selects_highest_disagreement_positions(model, cfg):
    model.eval()
    src, src_pad, _, _ = make_batch(cfg, [7, 5], [1, 1], seed=9)
    r = generate(model, src, src_pad, n_passes=3, policy="jsd",
                 lengths=torch.tensor([12, 8]), record_trace=True)
    p0, p1 = r.trace[0], r.trace[1]
    for b, L in enumerate([12, 8]):
        n1 = (L * 2) // 3
        chosen = p1["selected"][b, :L].nonzero().squeeze(1)
        top = p0["jsd"][b, :L].argsort(descending=True, stable=True)[:n1]
        # equal sets unless ties at the boundary
        thr = p0["jsd"][b, :L].sort(descending=True).values[n1 - 1]
        assert (p0["jsd"][b, chosen] >= thr - 1e-9).all()
        assert len(chosen) == len(top) == n1


@torch.no_grad()
def test_random_policy_deterministic_by_seed(model, cfg):
    model.eval()
    src, src_pad, _, _ = make_batch(cfg, [6, 6], [1, 1])
    kw = dict(n_passes=4, policy="random", lengths=torch.tensor([16, 16]), record_trace=True,
              sent_ids=torch.tensor([0, 1]))
    a = generate(model, src, src_pad, seed=1, **kw)
    b = generate(model, src, src_pad, seed=1, **kw)
    c = generate(model, src, src_pad, seed=2, **kw)
    assert all(torch.equal(x["selected"], y["selected"]) for x, y in zip(a.trace, b.trace))
    assert any(not torch.equal(x["selected"], y["selected"]) for x, y in zip(a.trace, c.trace))


@torch.no_grad()
def test_cached_cross_kv_equals_uncached(model, cfg):
    model.eval()
    src, src_pad, tgt, tgt_len = make_batch(cfg, [5, 9], [6, 11])
    canvas, _ = make_canvas(tgt, tgt_len)
    mem, _, _ = model.encode(src, src_pad)
    pad = model.canvas_padding(tgt_len, canvas.shape[1])
    a = model.branch_hidden(canvas, pad, mem, src_pad)
    b = model.branch_hidden(canvas, pad, mem, src_pad, kv=model.cross_kv(mem))
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(a, b))


@torch.no_grad()
def test_generation_deterministic_and_respects_oracle_lengths(model, cfg):
    model.eval()
    src, src_pad, _, _ = make_batch(cfg, [6, 3], [1, 1])
    lengths = torch.tensor([4, 13])
    a = generate(model, src, src_pad, n_passes=4, lengths=lengths)
    b = generate(model, src, src_pad, n_passes=4, lengths=lengths)
    assert torch.equal(a.tokens, b.tokens) and torch.equal(a.lengths, lengths)


def test_generate_requires_eval_mode(model, cfg):
    import pytest
    src, src_pad, _, _ = make_batch(cfg, [4], [1])
    model.train()
    with pytest.raises(AssertionError):
        generate(model, src, src_pad)


@torch.no_grad()
def test_position_chunking_changes_memory_only(model, cfg):
    """Stage-4 memory fix: generate() computes head + signals in chunks of selected
    positions. Every signal is per position, so any chunk size must give the same
    tokens, selections and per-branch argmaxes, and the same scores to rounding."""
    model.eval()
    src, src_pad, _, _ = make_batch(cfg, [5, 9, 7, 4], [1, 1, 1, 1], seed=3)
    lengths = torch.tensor([12, 16, 9, 3])
    for policy in ("jsd", "confidence", "random", "combined"):
        ref = generate(model, src, src_pad, n_passes=4, policy=policy, lengths=lengths,
                       sent_ids=torch.arange(4), record_trace=True, pos_chunk=10**6)
        for chunk in (1, 3, 7):
            r = generate(model, src, src_pad, n_passes=4, policy=policy, lengths=lengths,
                         sent_ids=torch.arange(4), record_trace=True, pos_chunk=chunk)
            assert torch.equal(r.tokens, ref.tokens) and torch.equal(r.passes, ref.passes)
            for a, b in zip(r.trace, ref.trace):
                assert torch.equal(a["selected"], b["selected"])
                assert torch.equal(a["branch_argmax"], b["branch_argmax"])
                assert torch.allclose(a["jsd"], b["jsd"], rtol=1e-5, atol=1e-9)
                assert torch.allclose(a["kappa"], b["kappa"], rtol=1e-5, atol=1e-9)
                assert torch.equal(a["argmax_disagreement"], b["argmax_disagreement"])
