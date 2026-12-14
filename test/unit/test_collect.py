"""train.collect on tiny random models (CPU, fp32): the capture is read-only, agrees with the engine, reads the last
layer exactly and keeps the measurement schedule; train/extract_traces.py turns an all-position capture into aligned
(s, R) rows.

    CUDA_VISIBLE_DEVICES= python -m pytest test/unit/test_collect.py -q
"""
import json

import numpy as np
import pytest
import torch
from transformers import Qwen3Config
from transformers.models.qwen3 import modeling_qwen3
from transformers.models.qwen3_5 import configuration_qwen3_5, modeling_qwen3_5

from dflash.batch import BatchEngine
from train.collect import capture
from train.collect.lens import TOPK, block_metrics
from dflash.model import DFlashDraftModel

VOCAB, HIDDEN, EOS, MASK, BLOCK = 40, 64, 38, 39, 4
COMMON = dict(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=128, num_attention_heads=4,
              num_key_value_heads=2, head_dim=16, max_position_embeddings=512, initializer_range=0.2)


def _target(kind):
    torch.manual_seed(1)
    if kind == "qwen3":
        return modeling_qwen3.Qwen3ForCausalLM(Qwen3Config(num_hidden_layers=4, **COMMON)).eval().float()
    config = configuration_qwen3_5.Qwen3_5TextConfig(
        num_hidden_layers=4, layer_types=["linear_attention", "full_attention"] * 2, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
        **COMMON)
    return modeling_qwen3_5.Qwen3_5ForCausalLM(config).eval().float()


def _draft():
    torch.manual_seed(2)
    config = Qwen3Config(num_hidden_layers=2, layer_types=["full_attention"] * 2, **COMMON)
    config.num_target_layers = 4
    config.dflash_config = {"target_layer_ids": [0, 2], "mask_token_id": MASK, "block_size": BLOCK}
    return DFlashDraftModel(config).eval().float()


def _prompts():
    generator = torch.Generator().manual_seed(3)
    return [torch.randint(0, EOS, (n,), generator=generator) for n in (20, 23, 17)]


SCHEDULE = capture.Schedule(skip=3, max_measured=8, stride=2)


@pytest.mark.parametrize("kind", ["qwen3", "qwen3.5"])
def test_capture_is_read_only_and_consistent(kind, tmp_path):
    target, draft = _target(kind), _draft()
    prompts = _prompts()
    plain = BatchEngine(target, draft, eos_ids=[EOS])
    expected = [plain.run_batch([p], SCHEDULE.end, block_size=BLOCK)["tokens"][0] for p in prompts]
    meta = capture.run(target, draft, prompts, eos_ids=[EOS], out_dir=tmp_path, schedule=SCHEDULE,
                       natural_eos=False, block_size=BLOCK, calib_positions=64, calib_min_position=0,
                       log=lambda *_: None)
    assert "compute_logits" not in draft.__dict__  # the wrapper is gone
    num_layers = target.config.num_hidden_layers
    for request, tokens in zip(meta["requests"], expected):
        assert request["engine_check"]["ok"]
        assert request["output_tokens"] == len(tokens) == SCHEDULE.end
        # Hooks and lens work in the forward hooks must not change a single token.
        verifies = json.loads((tmp_path / f"verifies_r{request['index']}.json").read_text())
        assert [tokens[0]] + sum((v["committed"] for v in verifies), []) == tokens
        blocks = dict(np.load(tmp_path / f"blocks_r{request['index']}.npz"))
        # fp32 on CPU: the last layer's logit lens is the verify readout.
        assert blocks["lens_check_top1"].all()
        ks = blocks["k"][blocks["measured"]]
        assert sorted(ks.tolist()) == list(range(SCHEDULE.skip, SCHEDULE.end, SCHEDULE.stride))
        assert request["measured"] == SCHEDULE.max_measured
        for b in range(len(blocks["cls"])):
            tau, cls = int(blocks["tau"][b]), blocks["cls"][b]
            assert (cls[:tau] == capture.CLASS_CODES["A"]).all()
            assert cls[tau] in (capture.CLASS_CODES["R1"], capture.CLASS_CODES["B"])
            assert (blocks["t"][b, :tau] == blocks["d"][b, :tau]).all()
            if tau < BLOCK - 1:
                assert blocks["t"][b, tau] != blocks["d"][b, tau]
                assert blocks["final_margin_dc"][b, tau] <= 0
        assert blocks["logit_top10"].shape[1:] == (BLOCK, num_layers + 1, TOPK)
        saved = torch.load(tmp_path / f"states_r{request['index']}.pt")
        assert saved["states"].shape == (SCHEDULE.max_measured, num_layers + 1, HIDDEN)


def test_extract_traces_aligns_states_and_labels(tmp_path):
    """An all-position capture -> (h_{k-1} for x_k, drafter stats of x_k, R = tau + 1) per block."""
    import extract_traces
    target, draft = _target("qwen3"), _draft()
    capture.run(target, draft, _prompts()[:1], eos_ids=[EOS], out_dir=tmp_path, schedule=SCHEDULE,
                natural_eos=False, block_size=BLOCK, calib_positions=64, calib_min_position=0, state_positions="all",
                log=lambda *_: None)
    extract_traces.D = BLOCK - 1
    try:
        out = extract_traces.load_request((tmp_path, 0, [2]))
    finally:
        extract_traces.D = 15
    blocks = dict(np.load(tmp_path / "blocks_r0.npz"))
    saved = torch.load(tmp_path / "states_r0.pt")
    rows = out["block"]
    assert len(rows) and out["h"][2].shape == (len(rows), BLOCK - 1, HIDDEN)
    assert (out["R"] == blocks["tau"][rows] + 1).all()
    assert np.allclose(out["draft"][..., 0], blocks["draft_logp_d"][rows, :BLOCK - 1])
    # Row k - 1 of the block (the state that judges x_k) is what the capture stored at position k - 1.
    b, k = int(rows[0]), 1
    i = [n for n, (bb, pp) in enumerate(zip(saved["block"].tolist(), saved["pos"].tolist())) if (bb, pp) == (b, k - 1)][0]
    got = torch.from_numpy(out["h"][2][0, k - 1].view(np.int16)).view(torch.bfloat16)
    assert torch.equal(got, saved["states"][i, 2])


def test_block_metrics_definitions():
    torch.manual_seed(0)
    norm = torch.nn.Identity()
    weight = torch.randn(VOCAB, HIDDEN)
    lens = capture.Lens(norm, weight)
    states = torch.randn(3, BLOCK, HIDDEN)
    final = states[-1] @ weight.T
    ids = torch.tensor([1, int(final[0].argmax()), 5, 7])
    m = block_metrics(lens, states, final, final[:-1], ids)
    assert m["logit_rank_t"][:, -1].tolist() == [0] * BLOCK
    assert m["final_rank_d"][0] == 0 and m["final_margin_dc"][0] > 0
    np.testing.assert_allclose(m["cos_final"][:, -1], 1, rtol=1e-6)
    # Exact split of the squared distance: radial + angular = total.
    a = states / 1.0
    cos = torch.nn.functional.cosine_similarity(a, a[-1:], dim=-1).T.numpy()
    na, nb = a.norm(dim=-1).T.numpy(), a[-1].norm(dim=-1).numpy()[:, None]
    np.testing.assert_allclose(m["dist2_tf"], m["radial_tf"] + 2 * na * nb * (1 - cos), rtol=1e-4, atol=1e-4)
