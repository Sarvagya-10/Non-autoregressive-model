"""Architecture tests: parameter counts, shapes, vocabulary, branch independence,
encoder aggregation (A2(i)) and encoder gradient flow."""
import math

import pytest
import torch

from conftest import make_batch, tiny_config
from src.models.architectures.cepr import CEPRNet
from src.models.config import NUM_SPECIALS, CEPRConfig
from src.training.losses import cepr_loss
from src.training.masking import make_canvas


# ARCH v0.2.1 section 8.3 (independently reproduced by the Stage-2 reviewer).
@pytest.mark.parametrize("name,overrides,expected", [
    ("reference", {}, 6_767_177),
    ("A_no_cross_encoder", {"use_a2": False}, 6_767_168),
    ("C_single_decoder_K1x4", {"n_branches": 1, "blocks_per_branch": 4}, 6_766_665),
    ("H_K4x1", {"n_branches": 4, "blocks_per_branch": 1}, 6_768_201),
    ("H_K3x1_ff1367", {"n_branches": 3, "blocks_per_branch": 1, "d_ff_dec": 1367}, 6_767_438),
    ("NAT_MaskPredict", {"use_a2": False, "n_branches": 1, "blocks_per_branch": 4}, 6_766_656),
])
def test_parameter_counts_match_approved_design(name, overrides, expected):
    assert CEPRNet(CEPRConfig(**overrides)).num_parameters() == expected


def test_reference_breakdown():
    m = CEPRNet(CEPRConfig())
    count = lambda mod: sum(p.numel() for p in mod.parameters())  # noqa: E731
    assert m.embed.weight.numel() == 4096 * 256
    assert m.pos_src.numel() + m.pos_tgt.numel() == 32_768
    assert count(m.encoder) == 3 * 658_432 + 512 + 9
    assert count(m.length_head) == 16_448
    assert count(m.branches) == 4 * 922_112 + 2 * 512
    assert len(m.branches) == 2 and all(len(b.blocks) == 2 for b in m.branches)


def test_shapes_and_vocab_dimension(model, cfg):
    src, src_pad, tgt, tgt_len = make_batch(cfg, [5, 9, 3], [7, 4, 10])
    mem, hs, len_logits = model.encode(src, src_pad)
    assert mem.shape == (3, 9, cfg.d_model)
    assert len(hs) == cfg.n_enc_layers + 1 and all(h.shape == mem.shape for h in hs)
    assert len_logits.shape == (3, cfg.max_tgt_len)
    canvas, select = make_canvas(tgt, tgt_len)
    pad = model.canvas_padding(tgt_len, tgt.shape[1])
    hidden = model.branch_hidden(canvas, pad, mem, src_pad)
    assert len(hidden) == cfg.n_branches and all(h.shape == (3, 10, cfg.d_model) for h in hidden)
    logp = model.branch_logprobs(hidden, select)
    assert logp.shape == (cfg.n_branches, int(select.sum()), cfg.vocab_size - NUM_SPECIALS)
    assert torch.allclose(logp.exp().sum(-1), torch.ones(()), atol=1e-5)


def test_full_size_vocab_dimension():
    m = CEPRNet(CEPRConfig()).eval()
    h = torch.zeros(2, 256)
    assert m.head_logits(h).shape == (2, 4090)


def test_branches_have_independent_parameters(model):
    b0, b1 = model.branches
    ptrs0 = {p.data_ptr() for p in b0.parameters()}
    ptrs1 = {p.data_ptr() for p in b1.parameters()}
    assert ptrs0.isdisjoint(ptrs1)
    w0 = b0.blocks[0].self_attn.q.weight
    w1 = b1.blocks[0].self_attn.q.weight
    assert not torch.equal(w0, w1), "branches must be independently initialised"


def test_branches_receive_independent_gradients(model, cfg):
    src, src_pad, tgt, tgt_len = make_batch(cfg, [6, 4], [5, 8])
    canvas, select = make_canvas(tgt, tgt_len, generator=torch.Generator().manual_seed(1))
    logp, len_logits = model.forward_train(src, src_pad, canvas, tgt_len, select)
    target = tgt[select] - NUM_SPECIALS
    # loss from branch 0 only -> branch 1 receives an exactly-zero gradient (torch.stack routes
    # zeros to unused inputs, so .grad exists but must be identically 0)
    (-logp[0].gather(1, target[:, None]).mean()).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.branches[0].parameters()
               if p.dim() > 1)
    assert all(p.grad is None or (p.grad == 0).all() for p in model.branches[1].parameters())
    model.zero_grad(set_to_none=True)
    # full loss -> both branches get non-zero, different gradients
    logp, len_logits = model.forward_train(src, src_pad, canvas, tgt_len, select)
    out = cepr_loss(logp, target, model.length_loss(len_logits, tgt_len))
    out["loss"].backward()
    g0 = model.branches[0].blocks[0].ffn.w1.weight.grad
    g1 = model.branches[1].blocks[0].ffn.w1.weight.grad
    assert g0.abs().sum() > 0 and g1.abs().sum() > 0 and not torch.allclose(g0, g1)


def test_a2_identity_init(model, cfg):
    model.eval()
    enc = model.encoder
    for l, w in enumerate(enc.a, start=2):
        expect = torch.zeros(l)
        expect[l - 1] = 1.0
        assert torch.equal(w.data, expect)
    alpha = enc.mix_weights()
    assert math.isclose(float(alpha.sum()), 1.0, abs_tol=1e-6)
    assert math.isclose(float(alpha[-1]), math.exp(4) / (3 + math.exp(4)), rel_tol=1e-5)  # 0.948
    # at init, block inputs equal the plain serial path: x_l = H_{l-1}
    src, src_pad, _, _ = make_batch(cfg, [7, 5], [3, 3])
    _, hs, _ = model.encode(src, src_pad)
    h = hs[0]
    for blk, h_next in zip(enc.blocks, hs[1:]):
        h = blk(h, src_pad)
        assert torch.allclose(h, h_next, atol=1e-6)


def test_no_a2_has_no_aggregation_params():
    m = CEPRNet(tiny_config(use_a2=False))
    assert not hasattr(m.encoder, "a") and m.encoder.mix_weights() is None


def test_encoder_layers_and_a2_receive_finite_gradients(model, cfg):
    src, src_pad, tgt, tgt_len = make_batch(cfg, [8, 5, 3], [6, 9, 4])
    canvas, select = make_canvas(tgt, tgt_len, generator=torch.Generator().manual_seed(2))
    logp, len_logits = model.forward_train(src, src_pad, canvas, tgt_len, select)
    out = cepr_loss(logp, tgt[select] - NUM_SPECIALS, model.length_loss(len_logits, tgt_len))
    out["loss"].backward()
    for i, blk in enumerate(model.encoder.blocks):
        norm = sum(p.grad.norm() ** 2 for p in blk.parameters()) ** 0.5
        assert torch.isfinite(norm) and norm > 1e-8, f"encoder layer {i} gradient {norm}"
    for w in model.encoder.a:
        assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum() > 0
    assert model.encoder.s.grad is not None and model.encoder.s.grad.abs().sum() > 0


def test_a2_weights_train_and_stay_stable(model, cfg):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    s0 = model.encoder.s.detach().clone()
    a0 = [w.detach().clone() for w in model.encoder.a]
    for step in range(20):
        src, src_pad, tgt, tgt_len = make_batch(cfg, [8, 6], [7, 5], seed=step)
        canvas, select = make_canvas(tgt, tgt_len, generator=torch.Generator().manual_seed(step))
        logp, len_logits = model.forward_train(src, src_pad, canvas, tgt_len, select)
        out = cepr_loss(logp, tgt[select] - NUM_SPECIALS, model.length_loss(len_logits, tgt_len))
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
    assert not torch.equal(model.encoder.s.detach(), s0), "mix weights must be trainable"
    assert all(not torch.equal(w.detach(), w0) for w, w0 in zip(model.encoder.a, a0)), \
        "DLCL input-aggregation weights must be trainable"
    assert all(torch.isfinite(w).all() for w in model.encoder.a)
    alpha = model.encoder.mix_weights()
    assert torch.isfinite(alpha).all() and math.isclose(float(alpha.sum()), 1.0, abs_tol=1e-5)
