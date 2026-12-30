"""Tests that pin spec constants and policy inputs (Stage-3 review MJ3, MJ2, m1-m5).

Each test names the reviewer's mutant(s) it kills:
  M15 fused (mixture) loss instead of per-branch CE   M16 lambda_len default 1.0
  M17 label-smoothing default 0                       M27 random policy ignores sentence id
  M28 jsd policy ranks by aleatoric entropy instead of JSD
"""
import math

import pytest
import torch
import torch.nn.functional as F

from conftest import make_batch, tiny_config
from src.models.architectures.cepr import CEPRNet
from src.models.config import MASK, NUM_SPECIALS, PAD, CEPRConfig
from src.models.refinement.refine import _norm_rank, _select, generate
from src.models.refinement.signals import branch_signals
from src.training.losses import cepr_loss, smoothed_nll


# ------------------------------------------------------------------ canonical loss (M15-M17)
def test_cepr_loss_defaults_match_hand_computation():
    torch.manual_seed(0)
    K, N, V = 2, 9, 30
    logp = F.log_softmax(torch.randn(K, N, V) * 2, -1)
    y = torch.randint(0, V, (N,))
    len_loss = torch.tensor(1.7)
    out = cepr_loss(logp, y, len_loss)          # DEFAULT eps and lambda_len
    eps, lam = 0.1, 0.1                          # ARCH v0.2.1 section 7.1
    q = torch.full((N, V), eps / V)
    q[torch.arange(N), y] += 1 - eps
    per_branch = torch.stack([(-(q * logp[k]).sum(-1)).mean() for k in range(K)])
    expected = per_branch.mean() + lam * len_loss
    assert torch.allclose(out["branch_losses"], per_branch, atol=1e-6)
    assert torch.allclose(out["loss"], expected, atol=1e-6)


def test_cepr_loss_is_per_branch_not_fused():
    """Two branches that are each confidently wrong in different places: the fused
    (mixture) NLL is much lower than the mean per-branch CE. The canonical loss must
    be the latter (ARCH section 7.1; the fused loss is forbidden, section 6.7)."""
    V = 4
    big = 20.0
    l1 = torch.tensor([[big, 0, 0, 0], [0, -big, 0, 0]])     # branch 1: right on row 0, wrong on row 1
    l2 = torch.tensor([[-big, 0, 0, 0], [big, 0, 0, 0]])     # branch 2: wrong on row 0, right... (target 0)
    logp = torch.stack([F.log_softmax(l1, -1), F.log_softmax(l2, -1)])
    y = torch.tensor([0, 0])
    out = cepr_loss(logp, y, torch.tensor(0.0), eps=0.0)
    per_branch = torch.stack([F.nll_loss(logp[k], y) for k in range(2)]).mean()
    fused = F.nll_loss(torch.logsumexp(logp, 0) - math.log(2), y)
    assert per_branch - fused > 4.0  # 5.0 here; a fused loss would be off by ~5 nats
    assert torch.allclose(out["token_loss"], per_branch, atol=1e-5)


def test_smoothing_spreads_over_restricted_vocab_only():
    lp = F.log_softmax(torch.randn(3, 11), -1)
    y = torch.tensor([0, 5, 10])
    got = smoothed_nll(lp, y, 0.1)
    manual = 0.9 * -lp.gather(1, y[:, None]).squeeze(1) + 0.1 * -lp.mean(1)
    assert torch.allclose(got, manual, atol=1e-6)


# ------------------------------------------------------------- jsd policy input (M28)
@torch.no_grad()
def test_jsd_policy_uses_independently_recomputed_jsd():
    """Recompute JSD from the branches OUTSIDE generate(); the trace's stored scores and
    the pass-1 selection must match it (not aleatoric entropy, not kappa)."""
    torch.manual_seed(3)
    model = CEPRNet(tiny_config()).eval()
    src, src_pad, _, _ = make_batch(model.cfg, [7, 5, 9], [1, 1, 1], seed=4)
    lengths = torch.tensor([12, 9, 16])
    r = generate(model, src, src_pad, n_passes=3, policy="jsd", lengths=lengths, record_trace=True)
    # independent pass-0 computation
    mem, _, _ = model.encode(src, src_pad)
    t = int(lengths.max())
    pad = model.canvas_padding(lengths, t)
    canvas = torch.full((3, t), MASK).masked_fill(pad, PAD)
    hidden = model.branch_hidden(canvas, pad, mem, src_pad)
    logits = torch.stack([model.head_logits(h) for h in hidden])          # (K,B,T,V°)
    lp = F.log_softmax(logits.double(), -1)
    lpb = torch.logsumexp(lp, 0) - math.log(lp.shape[0])
    jsd_ref = (lp.exp() * (lp - lpb)).sum(-1).mean(0)                     # float64 absolute form
    alea_ref = -(lp.exp() * lp).sum(-1).mean(0)
    valid = ~pad
    stored = r.trace[0]["jsd"].double()
    assert torch.allclose(stored[valid], jsd_ref[valid], rtol=1e-3, atol=1e-9)
    assert not torch.allclose(stored[valid], alea_ref[valid], rtol=1e-2)
    # pass-1 selection = top-n by independently computed jsd
    for b, L in enumerate(lengths.tolist()):
        n1 = (L * 2) // 3
        chosen = set(r.trace[1]["selected"][b, :L].nonzero().squeeze(1).tolist())
        top = set(jsd_ref[b, :L].argsort(descending=True)[:n1].tolist())
        assert chosen == top, (b, chosen, top)


# ------------------------------------------------------------ random policy (M27, m2)
@torch.no_grad()
def test_random_policy_depends_on_sentence_id_not_batch_position():
    torch.manual_seed(0)
    model = CEPRNet(tiny_config()).eval()
    src, src_pad, _, _ = make_batch(model.cfg, [6, 8, 5], [1, 1, 1], seed=2)
    lengths = torch.tensor([16, 16, 16])
    sids = torch.tensor([101, 202, 303])
    a = generate(model, src, src_pad, 4, "random", lengths=lengths, sent_ids=sids, record_trace=True)
    perm = torch.tensor([2, 0, 1])
    b = generate(model, src[perm], src_pad[perm], 4, "random", lengths=lengths[perm],
                 sent_ids=sids[perm], record_trace=True)
    for ta, tb in zip(a.trace, b.trace):
        assert torch.equal(ta["selected"][perm], tb["selected"])
    # a different sentence id for the same sentence gives a different selection
    c = generate(model, src, src_pad, 4, "random", lengths=lengths,
                 sent_ids=torch.tensor([999, 202, 303]), record_trace=True)
    assert any(not torch.equal(x["selected"][0], y["selected"][0]) for x, y in zip(a.trace[1:], c.trace[1:]))
    with pytest.raises(AssertionError):
        generate(model, src, src_pad, 4, "random", lengths=lengths)   # sent_ids required


# ------------------------------------------------------------- MJ1 under collapse
def test_collapsed_branches_make_jsd_policy_fall_back_to_confidence():
    """Identical branches -> JSD exactly 0 everywhere -> selection == confidence selection."""
    torch.manual_seed(1)
    lp = F.log_softmax(torch.randn(1, 20, 4090) * 3, -1)
    sig = branch_signals(torch.cat([lp, lp]))
    assert (sig["jsd"] == 0).all()
    valid = torch.ones(1, 20, dtype=torch.bool)
    n = torch.tensor([10])
    by_jsd = _select(sig["jsd"], sig["kappa"], valid, n)
    by_conf = _select(sig["kappa"], sig["kappa"], valid, n)
    assert torch.equal(by_jsd, by_conf)


# ------------------------------------------------------------- m1 combined-policy ties
def test_norm_rank_ties_have_no_positional_bias():
    valid = torch.tensor([[True] * 5 + [False]])
    r = _norm_rank(torch.zeros(1, 6), valid)
    assert torch.allclose(r[0, :5], torch.full((5,), 0.5))           # all tied -> same rank
    r = _norm_rank(torch.tensor([[1.0, 3.0, 2.0, 3.0, 0.0, 9.0]]), valid)
    assert torch.allclose(r[0, :5], torch.tensor([0.25, 0.875, 0.5, 0.875, 0.0]))
    assert r[0, 5] == 0                                                # padding


# ------------------------------------------------------------- m5 kappa resolution
def test_kappa_keeps_resolution_when_top_probability_rounds_to_one():
    lp = F.log_softmax(torch.tensor([[[30.0, 0, 0]], [[29.0, 0, 0]]]), -1)
    k = branch_signals(lp)["kappa"].item()
    assert 0 < k < 1e-10
    lp2 = F.log_softmax(torch.tensor([[[31.0, 0, 0]], [[30.0, 0, 0]]]), -1)
    assert branch_signals(lp2)["kappa"].item() < k                   # still ordered


# ------------------------------------------------------------- m3 float64
@torch.no_grad()
def test_generate_runs_in_float64():
    model = CEPRNet(tiny_config()).double().eval()
    src, src_pad, _, _ = make_batch(model.cfg, [5, 7], [1, 1])
    r = generate(model, src, src_pad, n_passes=3, record_trace=True)
    assert r.trace[0]["jsd"].dtype == torch.float64


# ------------------------------------------------------------- MJ2 vocabulary tied to tokenizer
@pytest.mark.parametrize("name,overrides,expected", [
    ("reference", {}, 6_702_670),
    ("A_no_cross_encoder", {"use_a2": False}, 6_702_661),
    ("C_single_decoder_K1x4", {"n_branches": 1, "blocks_per_branch": 4}, 6_702_158),
    ("H_K4x1", {"n_branches": 4, "blocks_per_branch": 1}, 6_703_694),
    ("H_K3x1_ff1367", {"n_branches": 3, "blocks_per_branch": 1, "d_ff_dec": 1367}, 6_702_931),
    ("NAT_MaskPredict", {"use_a2": False, "n_branches": 1, "blocks_per_branch": 4}, 6_702_149),
])
def test_parameter_counts_at_realised_vocab_3845(name, overrides, expected):
    """Every tied-head model shifts by exactly -251*257 = -64,507 (Stage-3 review MJ2)."""
    assert CEPRNet(CEPRConfig(vocab_size=3845, **overrides)).num_parameters() == expected


def test_tokenizer_rejects_ids_outside_realised_vocab():
    from src.data import e2e
    from src.data.tokenizer import E2ETokenizer
    if not e2e.tokenizer_path().exists():
        pytest.skip("tokenizer not built (run python -m src.data.e2e --prepare)")
    tok = E2ETokenizer.from_file(e2e.tokenizer_path())
    assert tok.vocab_size == 3845
    assert tok.decode([NUM_SPECIALS, NUM_SPECIALS + 1]) != ""
    with pytest.raises(ValueError):
        tok.decode([tok.vocab_size])
    with pytest.raises(ValueError):
        tok.decode([4000])


# ---------------------------------------------------------------- Stage-4 review MJ1 / m6
def _independent_pass(model, src, src_pad, canvas, lengths):
    """Fused prediction and signals recomputed OUTSIDE generate(), straight from the
    spec: p_k = softmax(head(h_k)) over V°, p_bar = mean_k p_k, y = argmax p_bar,
    kappa = 1 - max p_bar, per-branch argmax, pairwise argmax disagreement."""
    mem, _, _ = model.encode(src, src_pad)
    pad = model.canvas_padding(lengths, canvas.shape[1])
    hid = model.branch_hidden(canvas.masked_fill(pad, PAD), pad, mem, src_pad)
    p = torch.stack([torch.softmax(model.head_logits(h), -1) for h in hid], 0)   # (K,B,T,V°)
    p_bar = p.mean(0)
    am = p.argmax(-1)
    k = p.shape[0]
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    dis = torch.stack([(am[i] != am[j]).double() for i, j in pairs], 0).mean(0) if pairs \
        else torch.zeros_like(p_bar[..., 0])
    return {"y": p_bar.argmax(-1) + NUM_SPECIALS, "kappa": 1 - p_bar.max(-1).values,
            "branch_argmax": am + NUM_SPECIALS, "dis": dis, "valid": ~pad}


@torch.no_grad()
@pytest.mark.parametrize("k", [1, 2, 3])
def test_generate_emits_fused_argmax_and_fused_kappa(k):
    """MJ1: tokens, kappa, confidence-policy selection and trace fields of generate()
    must equal an independent recomputation (kills 'branch-0 argmax' / 'branch-0 kappa'
    mutants M4/M5 and trace mutants M3/M6)."""
    cfg = tiny_config(n_branches=k)
    torch.manual_seed(11)
    model = CEPRNet(cfg).double().eval()
    src, src_pad, _, _ = make_batch(cfg, [6, 9, 4], [1, 1, 1], seed=5)
    lengths = torch.tensor([10, 14, 7])
    n_passes = 4
    r = generate(model, src, src_pad, n_passes=n_passes, policy="confidence",
                 lengths=lengths, record_trace=True)
    t_max = int(lengths.max())
    # pass 0: all-MASK canvas
    ref0 = _independent_pass(model, src, src_pad, torch.full((3, t_max), MASK), lengths)
    v = ref0["valid"]
    tr0 = r.trace[0]
    assert torch.equal(tr0["tokens"][v], ref0["y"][v])
    assert torch.allclose(tr0["kappa"][v], ref0["kappa"][v], rtol=1e-9, atol=1e-12)
    assert torch.equal(tr0["branch_argmax"][:, v], ref0["branch_argmax"][:, v])
    assert torch.equal(tr0["argmax_disagreement"][v], ref0["dis"][v])
    assert (tr0["branch_argmax"][:, ~v] == -1).all()
    # pass 1: confidence policy re-masks the n_1 positions with LARGEST kappa (least confident)
    n1 = (lengths * (n_passes - 1)) // n_passes
    for b in range(3):
        L = int(lengths[b])
        top = set(torch.topk(ref0["kappa"][b, :L], int(n1[b])).indices.tolist())
        assert set(r.trace[1]["selected"][b].nonzero().flatten().tolist()) == top
    # pass 1 re-predictions at selected positions = fused argmax on the re-masked canvas
    sel1 = r.trace[1]["selected"]
    canvas1 = tr0["tokens"].masked_fill(sel1, MASK)
    ref1 = _independent_pass(model, src, src_pad, canvas1, lengths)
    assert torch.equal(r.trace[1]["tokens"][sel1], ref1["y"][sel1])
    assert torch.allclose(r.trace[1]["kappa"][sel1], ref1["kappa"][sel1], rtol=1e-9, atol=1e-12)
    keep = v & ~sel1
    assert torch.equal(r.trace[1]["tokens"][keep], tr0["tokens"][keep])
