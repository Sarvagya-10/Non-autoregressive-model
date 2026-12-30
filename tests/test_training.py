"""Training-mechanics tests: forward, backward, gradient existence/finiteness,
optimizer update, loss reduction on a fixed small batch, full-size CPU step."""
import torch

from conftest import make_batch, tiny_config
from src.models.architectures.cepr import CEPRNet
from src.models.config import NUM_SPECIALS, CEPRConfig
from src.training.losses import cepr_loss
from src.training.masking import make_canvas


def _step_loss(model, batch, seed, mode="uniform"):
    src, src_pad, tgt, tgt_len = batch
    canvas, select = make_canvas(tgt, tgt_len, mode, torch.Generator().manual_seed(seed))
    logp, ll = model.forward_train(src, src_pad, canvas, tgt_len, select)
    return cepr_loss(logp, tgt[select] - NUM_SPECIALS, model.length_loss(ll, tgt_len))


def test_every_parameter_gets_a_finite_gradient(model, cfg):
    batch = make_batch(cfg, [8, 5, 3, 6], [6, 9, 4, 16])
    out = _step_loss(model, batch, 0)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"{name} has no gradient"
        assert torch.isfinite(p.grad).all(), f"{name} has non-finite gradient"
        if name == "out_bias":
            assert (p.grad[:NUM_SPECIALS] == 0).all()  # specials are never predicted
        elif name not in ("pos_src", "pos_tgt", "embed.weight"):
            assert p.grad.abs().sum() > 0, f"{name} gradient is identically zero"


def test_optimizer_update_changes_parameters(model, cfg):
    batch = make_batch(cfg, [6, 6], [7, 5])
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    _step_loss(model, batch, 0)["loss"].backward()
    opt.step()
    changed = [n for n, p in model.named_parameters() if not torch.equal(before[n], p.detach())]
    assert len(changed) == len(before)


def test_loss_decreases_on_fixed_small_batch():
    torch.manual_seed(0)
    cfg = tiny_config(dropout=0.0)
    model = CEPRNet(cfg)
    batch = make_batch(cfg, [7, 5, 9, 4], [6, 8, 5, 7], seed=11)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for step in range(150):
        out = _step_loss(model, batch, step, mode="full")
        opt.zero_grad()
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if first is None:
            first = float(out["token_loss"])
    last = float(out["token_loss"])
    assert last < 0.25 * first, (first, last)


def test_full_size_reference_cpu_forward_backward():
    torch.manual_seed(0)
    model = CEPRNet(CEPRConfig())
    cfg = model.cfg
    batch = make_batch(cfg, [20, 35, 12], [22, 40, 9])
    out = _step_loss(model, batch, 0)
    assert torch.isfinite(out["loss"]) and out["branch_losses"].shape == (2,)
    out["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    # initial loss ~ log|V°| (uniform predictions) -- sanity of the restricted head
    assert abs(float(out["token_loss"]) - torch.log(torch.tensor(4090.0)).item()) < 1.0


def test_training_step_is_reproducible():
    def run():
        torch.manual_seed(5)
        m = CEPRNet(tiny_config())
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        b = make_batch(m.cfg, [6, 4], [5, 7], seed=2)
        losses = []
        for s in range(3):
            torch.manual_seed(100 + s)  # dropout RNG
            out = _step_loss(m, b, s)
            opt.zero_grad()
            out["loss"].backward()
            opt.step()
            losses.append(float(out["loss"]))
        return losses
    assert run() == run()
