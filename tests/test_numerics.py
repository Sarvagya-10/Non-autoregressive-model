"""Numerical tests: stable disagreement (Bug C) and stable label-smoothed loss (Bug A)."""
import math

import pytest
import torch
import torch.nn.functional as F

from src.models.refinement.signals import (branch_signals, entropy, generalized_jsd,
                                           mean_logprob, pairwise_js)
from src.training.losses import smoothed_nll

SCALES = [1.0, 30.0, 1e4, 1e30]


def _js_reference(l1, l2):
    """Explicit float64 JS: 0.5 KL(P1||M) + 0.5 KL(P2||M), with 0 log 0 = 0."""
    p1, p2 = F.softmax(l1.double(), -1), F.softmax(l2.double(), -1)
    m = 0.5 * (p1 + p2)

    def kl(p, q):
        return torch.where(p > 0, p * (torch.log(p) - torch.log(q)), torch.zeros_like(p)).sum(-1)
    return 0.5 * kl(p1, m) + 0.5 * kl(p2, m)


def test_jsd_identical_distributions_is_zero():
    for scale in SCALES:
        lg = torch.randn(5, 4090) * scale
        lp = F.log_softmax(lg, -1)
        for k in (2, 3, 4):
            d = generalized_jsd(torch.stack([lp] * k, 0))
            assert (d == 0).all(), (scale, k, d.abs().max())  # EXACTLY zero (Stage-2 C6 / S3 MJ1)


def test_jsd_nearly_identical_is_small_positive():
    lg = torch.randn(6, 4090)
    lp1 = F.log_softmax(lg, -1)
    lp2 = F.log_softmax(lg + 1e-3 * torch.randn_like(lg), -1)
    d = pairwise_js(lp1, lp2)
    assert torch.isfinite(d).all() and (d >= 0).all() and (d < 1e-5).all()
    ref = _js_reference(lg, lp2)  # lp2 is a valid logit vector for the same distribution
    rel = ((d.double() - ref).abs() / ref).max()
    assert rel < 1e-2, rel  # relative precision even at d ~ 1e-7 (old absolute form: ~100%)
    assert (d > 0).any(), "a genuinely different pair must register non-zero divergence"


def test_jsd_disjoint_distributions_hits_log2():
    for scale in (30.0, 1e4, 1e30):
        lg1 = torch.full((3, 50), -scale)
        lg2 = torch.full((3, 50), -scale)
        lg1[:, 0] = scale
        lg2[:, 1] = scale
        d = pairwise_js(F.log_softmax(lg1, -1), F.log_softmax(lg2, -1))
        assert torch.isfinite(d).all()
        assert torch.allclose(d, torch.full_like(d, math.log(2)), atol=1e-5), (scale, d)


def test_jsd_matches_explicit_formula_on_realistic_logits():
    torch.manual_seed(0)
    for scale in (1.0, 5.0, 30.0):
        l1, l2 = torch.randn(64, 4090) * scale, torch.randn(64, 4090) * scale
        d = pairwise_js(F.log_softmax(l1, -1), F.log_softmax(l2, -1))
        assert torch.allclose(d.double(), _js_reference(l1, l2), rtol=1e-4, atol=1e-6)


def test_jsd_symmetric_and_bounded_general_k():
    torch.manual_seed(1)
    for k in (2, 3, 4):
        lp = F.log_softmax(torch.randn(k, 10, 300) * 10, -1)
        d = generalized_jsd(lp)
        assert ((d >= 0) & (d <= math.log(k) + 1e-6)).all()
        assert torch.allclose(d, generalized_jsd(lp.flip(0)), atol=1e-6)


def test_entropy_decomposition_holds():
    """H(p_bar) = mean_k H(p_k) + JSD (ARCH section 4.3)."""
    torch.manual_seed(2)
    lp = F.log_softmax(torch.randn(3, 20, 4090) * 3, -1)
    sig = branch_signals(lp)
    assert torch.allclose(sig["total_entropy"], sig["aleatoric"] + sig["jsd"], atol=1e-4)


def test_signals_handle_minus_inf_logprobs_with_finite_gradients():
    lg = torch.randn(2, 4, 30, requires_grad=True)
    blocked = torch.zeros(30, dtype=torch.bool)
    blocked[:5] = True
    lp = F.log_softmax(lg.masked_fill(blocked, float("-inf")), -1)  # -inf entries present
    sig = branch_signals(lp)
    # where every branch assigns p = 0, log p_bar sits at the floor (exp == 0 exactly), never NaN
    for name, v in sig.items():
        assert torch.isfinite(v).all(), name
    assert (sig["logp_bar"][..., :5] <= -1e29).all()
    assert (sig["logp_bar"][..., :5].exp() == 0).all()
    (sig["jsd"].sum() + sig["total_entropy"].sum() + sig["aleatoric"].sum()).backward()
    assert torch.isfinite(lg.grad).all()


@pytest.mark.parametrize("scale", [1.0, 30.0, 1e4])
def test_jsd_gradients_finite(scale):
    lg = (torch.randn(2, 8, 4090) * scale).requires_grad_()
    d = generalized_jsd(F.log_softmax(lg, -1))
    d.sum().backward()
    assert torch.isfinite(lg.grad).all()


def test_extreme_logits_all_signals_finite():
    for scale in SCALES:
        lp = F.log_softmax(torch.randn(3, 7, 4090) * scale, -1)
        sig = branch_signals(lp)
        for name, v in sig.items():
            assert torch.isfinite(v).all(), (scale, name)
        assert (sig["conf"] <= 1 + 1e-6).all() and (sig["kappa"] >= -1e-6).all()


def test_mean_logprob_is_normalised():
    lp = F.log_softmax(torch.randn(4, 9, 100) * 50, -1)
    assert torch.allclose(mean_logprob(lp).exp().sum(-1), torch.ones(9), atol=1e-5)
    assert torch.allclose(entropy(torch.zeros(1, 1)), torch.zeros(1))  # one-token vocab -> 0


# ---------------------------------------------------------------- Bug A: loss
def test_naive_full_vocab_smoothing_with_blocked_tokens_is_infinite():
    """Documents the reviewer's bug: smoothing over a vocab that contains -inf logits."""
    lg = torch.randn(4, 20)
    lg[:, :6] = float("-inf")
    loss = F.cross_entropy(lg, torch.tensor([7, 8, 9, 10]), label_smoothing=0.1)
    assert not torch.isfinite(loss)


@pytest.mark.parametrize("scale", [1.0, 30.0, 1e4])
def test_restricted_smoothed_loss_finite_with_finite_gradients(scale):
    lg = (torch.randn(16, 4090) * scale).requires_grad_()
    target = torch.randint(0, 4090, (16,))
    loss = smoothed_nll(F.log_softmax(lg, -1), target, eps=0.1).mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(lg.grad).all()


def test_restricted_smoothed_loss_matches_formula_and_eps0_is_nll():
    torch.manual_seed(3)
    lg = torch.randn(10, 50)
    t = torch.randint(0, 50, (10,))
    lp = F.log_softmax(lg, -1)
    q = torch.full((10, 50), 0.1 / 50)
    q[torch.arange(10), t] += 0.9
    manual = -(q * lp).sum(-1)
    assert torch.allclose(smoothed_nll(lp, t, 0.1), manual, atol=1e-6)
    assert torch.allclose(smoothed_nll(lp, t, 0.0), F.nll_loss(lp, t, reduction="none"))
    # equals torch's own label smoothing when nothing is blocked
    assert torch.allclose(smoothed_nll(lp, t, 0.1).mean(), F.cross_entropy(lg, t, label_smoothing=0.1),
                          atol=1e-6)


def test_restricted_loss_rejects_targets_outside_allowed_vocab():
    lp = F.log_softmax(torch.randn(3, 10), -1)
    with pytest.raises(AssertionError):
        smoothed_nll(lp, torch.tensor([1, 2, 10]), 0.1)
    with pytest.raises(AssertionError):
        smoothed_nll(lp, torch.tensor([-1, 2, 3]), 0.1)


def test_model_head_excludes_special_tokens_from_loss_and_smoothing():
    from conftest import tiny_config
    from src.models.architectures.cepr import CEPRNet, to_restricted
    from src.models.config import EOS, NUM_SPECIALS, PAD
    m = CEPRNet(tiny_config())
    h = torch.randn(5, m.cfg.d_model)
    lg = m.head_logits(h)
    assert lg.shape[-1] == m.cfg.vocab_size - NUM_SPECIALS and torch.isfinite(lg).all()
    with pytest.raises(AssertionError):
        to_restricted(torch.tensor([EOS]))
    with pytest.raises(AssertionError):
        to_restricted(torch.tensor([PAD]))
