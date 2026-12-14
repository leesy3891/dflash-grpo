"""Accepted-prefix GDN state without mixer replay (dflash/batch_gdn.py).

    CUDA_VISIBLE_DEVICES= python -m pytest test/unit/test_batch_gdn.py -q   # engine, torch form
    CUDA_VISIBLE_DEVICES=0 python -m pytest test/unit/test_batch_gdn.py -q  # Triton kernel
"""
import pytest
import torch

from dflash import batch_gdn

ROWS, STEPS, HEADS, KEY, VALUE = 5, 16, 4, 16, 16
KEPT = [0, 1, 7, 15, 16]


def _inputs(device, dtype, shape=(ROWS, STEPS, HEADS, KEY, VALUE)):
    rows, steps, heads, key, value = shape
    generator = torch.Generator().manual_seed(7)
    q, k = (torch.randn(rows, steps, heads, key, generator=generator) for _ in range(2))
    v = torch.randn(rows, steps, heads, value, generator=generator)
    g = -torch.rand(rows, steps, heads, generator=generator)
    beta = torch.rand(rows, steps, heads, generator=generator)
    state = torch.randn(rows, heads, key, value, generator=generator)
    return [x.to(device, dtype) for x in (q, k, v)] + [g.to(device), beta.to(device, dtype), state.to(device)]


def _check_selection(device, dtype, shape=(ROWS, STEPS, HEADS, KEY, VALUE)):
    """A row's prefix state is the state the full loop held after that token."""
    q, k, v, g, beta, state = _inputs(device, dtype, shape)
    lengths = torch.tensor(KEPT, device=device, dtype=torch.int32)
    snapshots = state.new_empty((shape[0], shape[1], *state.shape[1:]))
    full = state.clone()
    out = batch_gdn.recurrence(q, k, v, g, beta, state, final=full, snapshots=snapshots)
    assert torch.equal(full, snapshots[:, -1])
    prefix = state.clone()
    assert batch_gdn.recurrence(q, k, v, g, beta, prefix, lengths=lengths, output=False, final=prefix) is None
    stepped = state.clone()
    outputs = []
    for t in range(shape[1]):
        live = (lengths > t).int()
        outputs.append(batch_gdn.recurrence(*(x[:, t:t + 1] for x in (q, k, v, g, beta)), stepped,
                                            lengths=live, final=stepped))
    for row, kept in enumerate(KEPT):
        expected = state[row] if kept == 0 else snapshots[row, kept - 1]
        assert torch.equal(prefix[row], expected), f"prefix row {row}"
        assert torch.equal(stepped[row], expected), f"token-by-token row {row}"
        # A verify's outputs for the tokens it keeps are the AR outputs.
        for t in range(kept):
            assert torch.equal(outputs[t][row, 0], out[row, t]), f"output row {row} token {t}"
    return q, k, v, g, beta, state, out, full


def test_reference_prefix_is_intermediate_state():
    _check_selection("cpu", torch.float32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_kernel_prefix_is_intermediate_state(dtype):
    shape = (ROWS, STEPS, 32, 128, 128)
    q, k, v, g, beta, state, out, full = _check_selection("cuda", dtype, shape)
    cpu = [x.cpu() for x in (q, k, v, g, beta, state)]
    expected_state = cpu[-1].clone()
    expected = batch_gdn.recurrence(*cpu, final=expected_state)
    tolerance = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(full.cpu(), expected_state, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(out.cpu().float(), expected.float(), atol=tolerance, rtol=tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel")
def test_kernel_matches_fla_fused_recurrent():
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
    q, k, v, g, beta, state = _inputs("cuda", torch.bfloat16, (ROWS, STEPS, 32, 128, 128))
    final = state.clone()
    out = batch_gdn.recurrence(q, k, v, g, beta, state, final=final)
    expected, expected_state = fused_recurrent_gated_delta_rule(
        q, k, v, g=g, beta=beta, initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)
    torch.testing.assert_close(final, expected_state, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out.float(), expected.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(torch.cuda.is_available(), reason="fp32 CPU reference")
@pytest.mark.parametrize("mode", batch_gdn.MODES)
def test_engine_modes_match_greedy(mode):
    from test_batch_engine import BLOCK, EOS, NUM_TOKENS, _draft, _reference, _target
    from dflash.batch import BatchEngine

    target, draft = _target("qwen3.5"), _draft(True)
    generator = torch.Generator().manual_seed(3)
    prompts = [torch.randint(0, EOS, (n,), generator=generator) for n in (20, 23, 17)]
    engine = BatchEngine(target, draft, eos_ids=[EOS], gdn_rollback=mode)
    reference = [_reference(target, p) for p in prompts]
    for block in (1, BLOCK):
        result = engine.run_batch(prompts, NUM_TOKENS, block)
        assert result["tokens"] == reference, f"{mode} block={block}"
        assert result["gdn_rollback"] == mode
    kept = [n for row in result["kept"] for n in row]
    assert max(kept) > 1 and min(kept) == 1
    # Natural EOS leaves finished rows in the batch; their state must freeze.
    ar = engine.run_batch(prompts, NUM_TOKENS, 1, natural_eos=True)
    assert engine.run_batch(prompts, NUM_TOKENS, BLOCK, natural_eos=True)["tokens"] == ar["tokens"]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs a second GPU")
def test_kernel_on_non_default_device():
    """A sharded target calls the kernel on tensors that are not on cuda:0."""
    q, k, v, g, beta, state = _inputs("cuda:1", torch.bfloat16, (ROWS, STEPS, 32, 128, 128))
    final = state.clone()
    out = batch_gdn.recurrence(q, k, v, g, beta, state, final=final)
    expected_state = state.clone().to("cuda:0")
    expected = batch_gdn.recurrence(*(x.to("cuda:0") for x in (q, k, v, g, beta, state)), final=expected_state)
    assert torch.equal(final.cpu(), expected_state.cpu()) and torch.equal(out.cpu(), expected.cpu())
