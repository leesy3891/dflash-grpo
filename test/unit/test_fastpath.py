"""dflash.fastpath against the stock transformers paths it replaces.

CPU, fp32, tiny shapes: the folded-GQA attention and the small-batch experts
are reorderings of the same arithmetic, so they are compared to the stock
functions at rounding tolerance. The flash block-causal path only exists on
CUDA in half precision and is checked there when a card is available.
"""

import types

import pytest
import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeExperts

from dflash import fastpath


def _attention_inputs(heads, kv_heads, q, kv, dim, device="cpu", dtype=torch.float32):
    generator = torch.Generator().manual_seed(0)
    make = lambda h, n: torch.randn(1, h, n, dim, generator=generator).to(device, dtype)  # noqa: E731
    module = types.SimpleNamespace(num_key_value_groups=heads // kv_heads, is_causal=True)
    return module, make(heads, q), make(kv_heads, kv), make(kv_heads, kv)


def test_block_causal_mask_is_recognised_and_others_are_not():
    mask = fastpath._block_causal_mask(4, 12, "cpu")
    assert fastpath._is_block_causal(mask, 4, 12)
    padded = mask.clone()
    padded[..., 0] = False
    assert not fastpath._is_block_causal(padded, 4, 12)
    sliding = mask.clone()
    sliding[0, 0, -1, :3] = False
    assert not fastpath._is_block_causal(sliding, 4, 12)
    assert not fastpath._is_block_causal(mask.float(), 4, 12)


def test_folded_gqa_matches_stock_for_a_masked_verify_and_a_single_query():
    for q in (5, 1):
        module, query, key, value = _attention_inputs(8, 2, q, 29, 16)
        mask = fastpath._block_causal_mask(q, 29, "cpu")
        fastpath.counters.clear()
        fast, _ = fastpath.fast_sdpa_attention_forward(
            module, query, key, value, mask, scaling=0.3
        )
        stock, _ = sdpa_attention_forward(module, query, key, value, mask, scaling=0.3)
        assert fastpath.counters == {"attention:folded_gqa": 1}
        assert torch.allclose(fast, stock, atol=1e-6)


def test_prefill_shape_is_left_to_the_stock_function():
    module, query, key, value = _attention_inputs(8, 2, 9, 9, 16)
    fastpath.counters.clear()
    fast, _ = fastpath.fast_sdpa_attention_forward(module, query, key, value, None)
    stock, _ = sdpa_attention_forward(module, query, key, value, None)
    assert fastpath.counters == {"attention:stock": 1}
    assert torch.equal(fast, stock)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="flash kernel is CUDA-only")
def test_flash_block_causal_matches_the_masked_kernel_on_cuda():
    assert fastpath.flash_causal_supported("cuda:0")
    module, query, key, value = _attention_inputs(
        8, 2, 16, 500, 64, device="cuda:0", dtype=torch.bfloat16
    )
    mask = fastpath._block_causal_mask(16, 500, "cuda:0")
    fastpath.counters.clear()
    fast, _ = fastpath.fast_sdpa_attention_forward(module, query, key, value, mask)
    stock, _ = sdpa_attention_forward(module, query, key, value, mask)
    assert fastpath.counters == {"attention:flash_block_causal": 1}
    assert (fast.float() - stock.float()).abs().max() < 2e-2
    # a mask the kernel cannot express must not take the flash path
    mask = mask.clone()
    mask[..., 3] = False
    fastpath.counters.clear()
    fast, _ = fastpath.fast_sdpa_attention_forward(module, query, key, value, mask)
    stock, _ = sdpa_attention_forward(module, query, key, value, mask)
    assert "attention:flash_block_causal" not in fastpath.counters
    assert (fast.float() - stock.float()).abs().max() < 2e-2


def test_small_batch_experts_match_the_eager_loop():
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts

    config = types.SimpleNamespace(
        num_experts=12, hidden_size=24, moe_intermediate_size=10, hidden_act="silu",
        hidden_activation="gelu_pytorch_tanh", _experts_implementation="eager",
    )
    for cls in (Qwen3_5MoeExperts, Gemma4TextExperts):
        torch.manual_seed(0)
        experts = cls(config)
        torch.nn.init.normal_(experts.gate_up_proj, std=0.3)
        torch.nn.init.normal_(experts.down_proj, std=0.3)
        for tokens in (1, 7):
            hidden = torch.randn(tokens, 24)
            weights, index = torch.rand(tokens, 12).softmax(-1).topk(3, dim=-1)
            eager = experts(hidden, index, weights)
            fast = fastpath.small_batch_experts_forward(experts, hidden, index, weights)
            assert torch.allclose(fast, eager, atol=1e-5)


VOCAB, HIDDEN = 32, 64


def _dense_model():
    """A tiny dense Qwen3 (the helper of the removed arch harness tests)."""
    from transformers import Qwen3Config
    from transformers.models.qwen3 import modeling_qwen3
    config = Qwen3Config(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        num_hidden_layers=4, max_position_embeddings=256,
        initializer_range=0.2,
    )
    torch.manual_seed(0)
    return modeling_qwen3.Qwen3ForCausalLM(config).to(torch.float32).eval()


def test_install_flags_only_the_target_and_changes_no_logits():

    model = _dense_model()
    ids = torch.randint(0, VOCAB, (1, 20), generator=torch.Generator().manual_seed(1))

    def verify():
        from transformers import DynamicCache

        cache = DynamicCache(config=model.config)
        with torch.no_grad():
            model(input_ids=ids[:, :12], past_key_values=cache, use_cache=True)
            return model(input_ids=ids[:, 12:], past_key_values=cache, use_cache=True).logits

    before = verify()
    report = fastpath.install(model)
    assert report["attention"] == "fast" and report["attention_modules"] == 4
    assert report["experts"] == "stock"
    fastpath.counters.clear()
    after = verify()
    assert fastpath.counters.get("attention:folded_gqa") == 4
    assert torch.allclose(before, after, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel is CUDA-only")
def test_triton_experts_match_the_eager_loop_on_cuda():
    config = types.SimpleNamespace(
        num_experts=12, hidden_size=200, moe_intermediate_size=70, hidden_act="silu",
        _experts_implementation="eager",
    )
    torch.manual_seed(0)
    experts = Qwen3_5MoeExperts(config).to("cuda:0", torch.bfloat16)
    torch.nn.init.normal_(experts.gate_up_proj, std=0.1)
    torch.nn.init.normal_(experts.down_proj, std=0.1)
    # the same bf16 weights in fp32, so the reference carries no rounding
    reference = Qwen3_5MoeExperts(config).to("cuda:0")
    reference.load_state_dict({k: v.float() for k, v in experts.state_dict().items()})
    for tokens in (1, 16, 23):
        hidden = torch.randn(tokens, 200, device="cuda:0", dtype=torch.bfloat16)
        weights, index = torch.rand(tokens, 12, device="cuda:0").softmax(-1).topk(3, dim=-1)
        weights = weights.to(torch.bfloat16)
        exact = reference(hidden.float(), index, weights.float())
        eager = experts(hidden, index, weights).float()
        fastpath.counters.clear()
        fast = fastpath.small_batch_experts_forward(experts, hidden, index, weights)
        assert fastpath.counters == {"experts:triton": 1}
        # no further from the fp32 result than the stock bf16 loop is
        assert (fast.float() - exact).abs().max() <= 1.5 * (eager - exact).abs().max() + 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA flash kernel")
def test_sliding_prefill_uses_windowed_flash():
    """A sliding-window prefill mask is served by the windowed kernel, exactly."""
    from types import SimpleNamespace
    from torch.nn import functional as F
    from dflash import fastpath

    torch.manual_seed(7)
    length, window = 700, 128
    query = torch.randn(1, 8, length, 64, device="cuda", dtype=torch.bfloat16)
    key, value = (torch.randn(1, 4, length, 64, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    position = torch.arange(length, device="cuda")
    distance = position[:, None] - position[None, :]
    mask = ((distance >= 0) & (distance < window))[None, None]
    module = SimpleNamespace(is_causal=True, num_key_value_groups=2)
    fastpath.counters.clear()
    out, _ = fastpath.fast_sdpa_attention_forward(module, query, key, value, mask, scaling=0.125, sliding_window=window)
    assert fastpath.counters == {"attention:flash_window": 1}
    expected = F.scaled_dot_product_attention(query, key.repeat_interleave(2, 1), value.repeat_interleave(2, 1),
                                              attn_mask=mask, scale=0.125)
    torch.testing.assert_close(out, expected.transpose(1, 2), atol=0.02, rtol=0.02)
    # Any other mask keeps the masked path.
    other = mask.clone(); other[..., 0, 5] = True
    fastpath.counters.clear()
    fastpath.fast_sdpa_attention_forward(module, query, key, value, other, scaling=0.125, sliding_window=window)
    assert "attention:flash_window" not in fastpath.counters
