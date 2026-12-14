"""The policy objective pieces (dflash.rejection_policy), the runtime cutter (``--mode policy``) and the fixed-prefix
selector (``--dcut prefix:K``), on CPU.

    CUDA_VISIBLE_DEVICES= python -m pytest test/unit/test_rejection_policy.py -q
"""
import math

import pytest
import torch

from dflash import dcut, early_cut
from dflash import rejection_policy as rp


def test_reward_table_and_decisions():
    R = torch.tensor([1, 5, 16])
    table = rp.reward_table(R)
    assert table.shape == (3, 16)
    assert table[0, 0] == 1 and table[1, 4] == 1 and table[2, 15] == 1
    assert math.isclose(table[1, 2].item(), 0.25) and math.isclose(table[0, 15].item(), 2.0 ** -15)
    logp = torch.log_softmax(torch.randn(64, 16), -1)
    assert ((rp.decide(logp) >= 1) & (rp.decide(logp) <= 16)).all()
    # A point mass decides itself under both rules; the Bayes rule maximizes sum_r pi(r) 2^-|a - r| (brute force).
    point = torch.full((1, 16), -1e4); point[0, 6] = 0
    assert rp.decide(point).item() == rp.decide(point, "bayes").item() == 7
    p = logp.exp()
    brute = torch.stack([(p * rp.reward(torch.tensor(a), torch.arange(1, 17))).sum(-1) for a in range(1, 17)], -1)
    assert torch.equal(rp.decide(logp, "bayes"), brute.argmax(-1) + 1)


def test_group_advantages_and_surrogate():
    u = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 0.5, 0.25, 0.5]])
    adv = rp.group_advantages(u, 1e-4)
    assert torch.equal(adv[0], torch.zeros(4))  # equal rewards: no RL signal
    assert abs(adv[1].mean().item()) < 1e-6 and abs(adv[1].std(unbiased=False).item() - 1) < 1e-3
    logp = torch.log_softmax(torch.randn(2, 16), -1)
    a = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    surr, ratio = rp.grpo_surrogate(logp, logp, a, adv, 0.2)
    assert torch.allclose(ratio, torch.ones_like(ratio))
    assert torch.allclose(surr, adv.mean(-1))
    # The clip: a ratio far above 1 + eps with a positive advantage contributes (1 + eps) A.
    bigger = logp.clone(); bigger[1, 4] += 2.0
    surr2, _ = rp.grpo_surrogate(bigger, logp, a, adv, 0.2)
    expect = (torch.tensor([1.2, 1, 1, 1]) * adv[1]).mean() if adv[1, 0] > 0 else surr2[1]
    assert torch.allclose(surr2[1], expect)


def test_exact_kl():
    p = torch.log_softmax(torch.randn(8, 16), -1)
    q = torch.log_softmax(torch.randn(8, 16), -1)
    assert torch.allclose(rp.kl_exact(p, p), torch.zeros(8), atol=1e-6)
    ref = torch.nn.functional.kl_div(q, p, log_target=True, reduction="none").sum(-1)
    assert torch.allclose(rp.kl_exact(p, q), ref, atol=1e-5)


def test_metrics_proxy():
    R = torch.tensor([1, 2, 16, 4])
    K = torch.tensor([1, 4, 8, 3])
    m = rp.metrics(R, K, num_layers=36, layer=12)
    assert m["accuracy"] == 0.25
    assert m["early_error"] == (0 + 0 + 8 + 1) / 4 and m["late_error"] == (0 + 2 + 0 + 0) / 4
    assert m["proxy"]["progress"] == (1 + 2 + 8 + 3) / 4
    assert m["proxy"]["cost"] == 16 * 12 + (1 + 4 + 8 + 3) / 4 * 24


@pytest.mark.parametrize("use_draft", [True, False])
def test_policy_cutter_matches_offline_policy(tmp_path, use_draft):
    torch.manual_seed(0)
    H, V, B = 32, 50, 5
    net = rp.PolicyNet(H, d_model=16, layers=1, heads=2, use_draft=use_draft).eval()
    rp.save(tmp_path / "p.pt", net, stage="grpo", layer=3, num_layers=8, block_size=16)
    cutter = early_cut.PolicyCutter(tmp_path / "p.pt", "cpu")
    assert cutter.layer == 3 and cutter.num_layers == 8
    block = torch.randint(0, V, (B, 16))
    logits = torch.randn(B, 15, V)
    cutter.drafted(logits, block)
    hidden = torch.randn(B, 16, H)
    widths = cutter._widths(hidden)
    draft = torch.stack([torch.log_softmax(logits, -1).gather(-1, block[:, 1:, None])[..., 0],
                         -(torch.softmax(logits, -1) * torch.log_softmax(logits, -1)).sum(-1),
                         logits.topk(2, -1).values[..., 0] - logits.topk(2, -1).values[..., 1]], -1)
    expect = rp.decide(torch.log_softmax(net(hidden[:, :15], draft), -1))
    assert torch.equal(widths, expect)
    layout = cutter.decide(hidden, [True] * (B - 1) + [False], 1, lambda w: w)
    assert layout[:-1] == widths[:-1].tolist() and layout[-1] == 1


def test_prefix_selector():
    assert dcut.parse_policy("prefix:3") == "prefix:3"
    with pytest.raises(ValueError):
        dcut.parse_policy("prefix:0")
    sel = dcut.Selector("prefix:3", 15, "cpu")
    out = sel.step(torch.randn(4, 15, 20), torch.randint(0, 20, (4, 15)), [0, 2, 3])
    assert out["keep"] == [2, 2, 2] and out["prefix"] == 3
    with pytest.raises(ValueError):
        dcut.Selector("prefix:17", 15, "cpu")
