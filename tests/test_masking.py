"""Masking / padding / EOS / length conventions (Bug B and section 1.3 of the directive)."""
import pytest
import torch

from conftest import make_batch, tiny_config
from src.models.architectures.cepr import CEPRNet
from src.models.config import EOS, MASK, NUM_SPECIALS, PAD
from src.models.refinement.refine import generate
from src.models.refinement.signals import branch_signals
from src.training.losses import cepr_loss
from src.training.masking import make_canvas


def _dense_logits(model, src, src_pad, canvas, lengths):
    mem, _, _ = model.encode(src, src_pad)
    pad = model.canvas_padding(lengths, canvas.shape[1])
    hidden = model.branch_hidden(canvas.masked_fill(pad, PAD), pad, mem, src_pad)
    return torch.stack([model.head_logits(h) for h in hidden], 0), pad


@torch.no_grad()
def test_padded_canvas_positions_do_not_affect_valid_outputs(model, cfg):
    model.eval()
    src, src_pad, tgt, tgt_len = make_batch(cfg, [6, 6], [4, 9])
    canvas, _ = make_canvas(tgt, tgt_len, mode="full")
    a, pad = _dense_logits(model, src, src_pad, canvas, tgt_len)
    # corrupt what sits at padded canvas positions: must not change valid outputs
    mem, _, _ = model.encode(src, src_pad)
    junk = canvas.clone()
    junk[pad] = torch.randint(NUM_SPECIALS, cfg.vocab_size, (int(pad.sum()),))
    hidden = model.branch_hidden(junk, pad, mem, src_pad)
    b = torch.stack([model.head_logits(h) for h in hidden], 0)
    valid = ~pad
    assert torch.allclose(a[:, valid], b[:, valid], atol=1e-6)


@torch.no_grad()
def test_padded_source_positions_do_not_affect_outputs(model, cfg):
    model.eval()
    src, src_pad, tgt, tgt_len = make_batch(cfg, [3, 8], [5, 5])
    canvas, _ = make_canvas(tgt, tgt_len, mode="full")
    a, pad = _dense_logits(model, src, src_pad, canvas, tgt_len)
    src2 = src.clone()
    src2[src_pad] = torch.randint(NUM_SPECIALS, cfg.vocab_size, (int(src_pad.sum()),))
    b, _ = _dense_logits(model, src2, src_pad, canvas, tgt_len)
    assert torch.allclose(a[:, ~pad], b[:, ~pad], atol=1e-6)


@torch.no_grad()
def test_batch_composition_invariance_variable_lengths(model, cfg):
    """An example decoded alone == the same example padded inside a batch of longer ones."""
    model.eval()
    src, src_pad, tgt, tgt_len = make_batch(cfg, [4, 11, 7], [3, 12, 6], seed=5)
    canvas, _ = make_canvas(tgt, tgt_len, mode="full")
    full, pad = _dense_logits(model, src, src_pad, canvas, tgt_len)
    s0, t0 = 4, 3
    alone, _ = _dense_logits(model, src[:1, :s0], src_pad[:1, :s0], canvas[:1, :t0], tgt_len[:1])
    assert torch.allclose(full[:, 0, :t0], alone[:, 0], atol=1e-5)
    r_batch = generate(model, src, src_pad, n_passes=3, policy="jsd")
    r_alone = generate(model, src[:1, :s0], src_pad[:1, :s0], n_passes=3, policy="jsd")
    L = int(r_alone.lengths[0])
    assert int(r_batch.lengths[0]) == L
    assert torch.equal(r_batch.tokens[0, :L], r_alone.tokens[0, :L])


def test_training_canvas_never_selects_padding(cfg):
    _, _, tgt, tgt_len = make_batch(cfg, [3] * 64, list(range(1, 17)) * 4, seed=3)
    for mode in ("uniform", "full"):
        for seed in range(20):
            canvas, select = make_canvas(tgt, tgt_len, mode, torch.Generator().manual_seed(seed))
            valid = torch.arange(tgt.shape[1])[None] < tgt_len[:, None]
            assert not (select & ~valid).any()
            assert (canvas[~valid] == PAD).all()
            assert (canvas[select] == MASK).all()
            assert torch.equal(canvas[valid & ~select], tgt[valid & ~select])
            n = select.sum(1)
            assert ((n >= 1) & (n <= tgt_len)).all()
            if mode == "full":
                assert torch.equal(n, tgt_len)


def test_uniform_masking_covers_full_range(cfg):
    """n ~ U{1..T}: both extremes (1 and T) must occur."""
    tgt_len = torch.full((2000,), 5)
    tgt = torch.full((2000, 5), 10)
    _, select = make_canvas(tgt, tgt_len, "uniform", torch.Generator().manual_seed(0))
    counts = torch.bincount(select.sum(1), minlength=6)[1:]
    assert (counts > 300).all(), counts  # ~400 each


def test_padding_contributes_nothing_to_loss(model, cfg):
    model.eval()
    src, src_pad, tgt, tgt_len = make_batch(cfg, [5, 5], [3, 8])
    canvas, select = make_canvas(tgt, tgt_len, generator=torch.Generator().manual_seed(0))
    logp, ll = model.forward_train(src, src_pad, canvas, tgt_len, select)
    l1 = cepr_loss(logp, tgt[select] - NUM_SPECIALS, model.length_loss(ll, tgt_len))["loss"]
    tgt2 = tgt.clone()
    valid = torch.arange(tgt.shape[1])[None] < tgt_len[:, None]
    tgt2[~valid] = 7  # garbage at padding positions
    canvas2, select2 = make_canvas(tgt2, tgt_len, generator=torch.Generator().manual_seed(0))
    assert torch.equal(select, select2)
    logp2, ll2 = model.forward_train(src, src_pad, canvas2, tgt_len, select2)
    l2 = cepr_loss(logp2, tgt2[select2] - NUM_SPECIALS, model.length_loss(ll2, tgt_len))["loss"]
    assert torch.allclose(l1, l2)


def test_forward_train_rejects_selected_padding(model, cfg):
    src, src_pad, tgt, tgt_len = make_batch(cfg, [4, 4], [2, 6])
    canvas, select = make_canvas(tgt, tgt_len)
    select[0, 5] = True  # padding position of row 0
    with pytest.raises(AssertionError):
        model.forward_train(src, src_pad, canvas, tgt_len, select)


def test_signals_zero_at_padding():
    logp = torch.log_softmax(torch.randn(2, 3, 7, 11), -1)
    valid = torch.arange(7)[None] < torch.tensor([7, 4, 1])[:, None]
    sig = branch_signals(logp, valid)
    for k in ("jsd", "kappa", "conf", "total_entropy", "aleatoric", "argmax_disagreement"):
        assert (sig[k][~valid] == 0).all()
        assert (sig[k][valid] != 0).any() or k == "argmax_disagreement"


@torch.no_grad()
def test_generation_never_selects_padding_and_emits_no_specials(model, cfg):
    model.eval()
    src, src_pad, _, _ = make_batch(cfg, [3, 9, 6, 12], [1, 1, 1, 1], seed=8)
    lengths = torch.tensor([1, 5, 11, 16])
    for policy in ("jsd", "confidence", "random", "combined"):
        r = generate(model, src, src_pad, n_passes=4, policy=policy, lengths=lengths,
                     sent_ids=torch.arange(4), record_trace=True)
        valid = torch.arange(r.tokens.shape[1])[None] < r.lengths[:, None]
        for tr in r.trace:
            assert not (tr["selected"] & ~valid).any()
            assert (tr["jsd"][~valid] == 0).all()
        assert (r.tokens[valid] >= NUM_SPECIALS).all(), "no special/EOS/MASK at valid positions"
        assert (r.tokens[~valid] == PAD).all()
        assert not (r.tokens == EOS).any() and not (r.tokens == MASK).any()


@torch.no_grad()
def test_length_prediction_clamped_and_never_empty(model, cfg):
    model.eval()
    src, src_pad, _, _ = make_batch(cfg, [4, 4], [1, 1])
    with torch.no_grad():
        model.length_head.bias.zero_()
        model.length_head.weight.zero_()
        model.length_head.bias[0] = 100.0           # class 0 <=> length 1
    r = generate(model, src, src_pad, n_passes=2)
    assert (r.lengths == 1).all() and (r.tokens[:, 0] >= NUM_SPECIALS).all()
    with torch.no_grad():
        model.length_head.bias.zero_()
        model.length_head.bias[-1] = 100.0          # last class <=> length T_max
    r = generate(model, src, src_pad, n_passes=2)
    assert (r.lengths == cfg.max_tgt_len).all()


def test_length_loss_rejects_empty_or_overlong_targets(model):
    logits = torch.zeros(2, model.cfg.max_tgt_len)
    with pytest.raises(AssertionError):
        model.length_loss(logits, torch.tensor([0, 3]))
    with pytest.raises(AssertionError):
        model.length_loss(logits, torch.tensor([3, model.cfg.max_tgt_len + 1]))
    assert torch.isfinite(model.length_loss(logits, torch.tensor([1, model.cfg.max_tgt_len])))


def test_overlong_inputs_rejected():
    m = CEPRNet(tiny_config())
    src = torch.full((1, 17), 9)
    with pytest.raises(AssertionError):
        m.encode(src, torch.zeros(1, 17, dtype=torch.bool))
