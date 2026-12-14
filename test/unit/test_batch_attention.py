"""GPU checks for ragged flash, including causal and draft sliding windows."""
import pytest
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from dflash.batch_attention import PagedKV, page_capacity


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA flash kernel")
@pytest.mark.parametrize("width", [1, 16])
@pytest.mark.parametrize("context_length", [37, 8192])
@pytest.mark.parametrize("causal,window", [(True, None), (False, None), (True, 8), (False, 8)])
def test_ragged_paged_flash_matches_math(width, causal, window, context_length):
    from dflash import fastpath

    torch.manual_seed(4)
    b, h, hk, d, capacity = 3, 8, 2, 128, page_capacity(context_length + 32)
    q = torch.randn(b, h, width, d, device="cuda", dtype=torch.bfloat16)
    buffers = [torch.randn(b, hk, capacity, d, device="cuda", dtype=q.dtype) for _ in range(2)]
    lengths = [context_length, context_length - 14, context_length - 6]
    for row, length in enumerate(lengths):
        for tensor in buffers:
            tensor[row, :, length:] = 1000  # invalid KV must never enter attention
    fastpath.counters.clear()
    actual = PagedKV(buffers, lengths, {}, "test").attend(q, causal=causal, window=window, scale=0.2)
    for row, length in enumerate(lengths):
        kpos = torch.arange(length, device="cuda")
        qpos = length - width + torch.arange(width, device="cuda")
        distance = qpos[:, None] - kpos[None]
        mask = torch.ones_like(distance, dtype=torch.bool)
        if causal:
            mask &= distance >= 0
        if window is not None:
            mask &= distance < window
            if not causal:
                mask &= distance > -window
        k, v = [t[row:row+1, :, :length].repeat_interleave(h // hk, dim=1) for t in buffers]
        with sdpa_kernel(SDPBackend.MATH):
            expected = F.scaled_dot_product_attention(q[row:row+1], k, v, attn_mask=mask, scale=0.2)
        torch.testing.assert_close(actual[row], expected[0].transpose(0, 1), atol=0.02, rtol=0.02)
    assert fastpath.counters == {"attention:flash_paged_test": 1}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA flash kernel")
@pytest.mark.parametrize("sliding", [False, True])
def test_draft_flash_after_ragged_cache_updates(sliding):
    from test_batch_engine import _draft
    from dflash.batch import DraftCache

    draft = _draft(sliding)
    layer = 1
    cache = DraftCache(draft.config, [3, 11, 15], 128)
    history_k = [[] for _ in range(3)]
    history_v = [[] for _ in range(3)]
    starts = [0, 0, 0]
    width, h, hk, dim = 4, 4, 2, 16
    for lengths in ([3, 11, 15], [0, 1, 3], [2, 4, 0]):
        ctx = max(lengths)
        cache.prepare_context(starts, lengths, ctx, width)
        keys, values = [torch.randn(3, hk, ctx+width, dim, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
        key, _ = cache.update(keys, values, layer)
        q = torch.randn(3, h, width, dim, device="cuda", dtype=torch.bfloat16)
        window = 8 if sliding else None
        actual = key._dflash_paged_kv.attend(q, causal=sliding, window=window)
        for row, n in enumerate(lengths):
            history_k[row].append(keys[row, :, :n])
            history_v[row].append(values[row, :, :n])
            k = torch.cat([*history_k[row], keys[row, :, ctx:]], dim=1)
            v = torch.cat([*history_v[row], values[row, :, ctx:]], dim=1)
            from dflash.model import _attention_mask
            mask = _attention_mask(q[row:row+1], k[None], is_causal=sliding, sliding_window=window)
            with sdpa_kernel(SDPBackend.MATH):
                expected = F.scaled_dot_product_attention(q[row:row+1], k[None], v[None], attn_mask=mask, enable_gqa=True)
            torch.testing.assert_close(actual[row], expected[0].transpose(0, 1), atol=0.02, rtol=0.02)
        starts = [s+n for s, n in zip(starts, lengths)]


def test_conv_rollback_only_records_kernel_window():
    from test_batch_engine import _target, EOS
    from dflash.batch import TargetCache, GDNTransaction
    from transformers import DynamicCache

    target = _target("qwen3.5")
    for length in (12, 128):
        cache = TargetCache(target.config, [length, length], length + 16)
        with torch.no_grad():
            for row in range(2):
                prefill = DynamicCache(config=target.config)
                target(input_ids=torch.randint(0, EOS, (1, length)), past_key_values=prefill, use_cache=True)
                cache.import_row(prefill, row)
            cache.prepare([length, length], 4)
            transaction = GDNTransaction(target, cache)
            try:
                target(input_ids=torch.ones(2, 4, dtype=torch.long),
                    position_ids=torch.arange(length, length+4)[None].expand(2, -1),
                    past_key_values=cache, attention_mask=cache.masks("cpu", target.config.layer_types), use_cache=True)
            finally:
                transaction.close()
            for _, state, hidden, saved in transaction.entries:
                assert not state.record_past
                assert hidden.shape[1] == 4
                for slot, tensor in saved["conv_states"].items():
                    assert tensor.shape[-1] == state.conv_kernel_size[slot]
                    assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
            transaction.restore_replay([1, 3])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("width", [1, 16])
def test_wide_head_ragged_matches_math(width):
    """Head dim 512 (Gemma-4 full attention): masked in-place path, ragged rows."""
    from dflash import fastpath

    torch.manual_seed(5)
    b, h, hk, d, capacity = 3, 16, 2, 512, page_capacity(700)
    q = torch.randn(b, h, width, d, device="cuda", dtype=torch.bfloat16)
    buffers = [torch.randn(b, hk, capacity, d, device="cuda", dtype=q.dtype) for _ in range(2)]
    lengths = [600, 586, 594]
    for row, length in enumerate(lengths):
        for tensor in buffers:
            tensor[row, :, length:] = 1000
    fastpath.counters.clear()
    actual = PagedKV(buffers, lengths, {}, "test").attend(q, causal=True, scale=0.05)
    for row, length in enumerate(lengths):
        qpos = length - width + torch.arange(width, device="cuda")
        mask = torch.arange(length, device="cuda")[None] <= qpos[:, None]
        k, v = [t[row:row+1, :, :length].repeat_interleave(h // hk, dim=1) for t in buffers]
        with sdpa_kernel(SDPBackend.MATH):
            expected = F.scaled_dot_product_attention(q[row:row+1], k, v, attn_mask=mask, scale=0.05)
        torch.testing.assert_close(actual[row], expected[0].transpose(0, 1), atol=0.02, rtol=0.02)
    assert fastpath.counters == {"attention:masked_paged_test": 1}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA flash kernel")
def test_target_sliding_storage_is_bounded_and_exact():
    """Sliding target layers: two windows of storage, ragged commits, compaction."""
    from types import SimpleNamespace
    from transformers import DynamicCache
    from dflash.batch import TargetCache

    torch.manual_seed(6)
    window, width, h, hk, d = 256, 16, 4, 2, 64
    config = SimpleNamespace(layer_types=["sliding_attention", "full_attention"], sliding_window=window)
    lengths = [300, 290]
    cache = TargetCache.__new__(TargetCache)  # no HF layer construction from a stub config
    DynamicCache.__init__(cache)
    cache._configure(config, lengths, 4096, True)
    history = [[torch.randn(hk, n, d, device="cuda", dtype=torch.bfloat16) for _ in range(2)] for n in lengths]
    # A prefill hands over the last window - 1 tokens of each row.
    for row in range(2):
        source = SimpleNamespace(keys=history[row][0][None, :, -(window-1):], values=history[row][1][None, :, -(window-1):])
        cache.import_row(SimpleNamespace(layers=[source]), row)
    generator = torch.Generator().manual_seed(0)
    for step in range(80):
        cache.prepare(lengths, width)
        new = [torch.randn(2, hk, width, d, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
        key, _ = cache.update(new[0], new[1], 0)
        assert cache.buffers[0][0].shape[2] == 2 * window
        q = torch.randn(2, h, width, d, device="cuda", dtype=torch.bfloat16)
        actual = key._dflash_paged_kv.attend(q, causal=True, window=window)
        kept = torch.randint(0, width + 1, (2,), generator=generator).tolist()
        for row in range(2):
            k, v = [torch.cat((history[row][i], new[i][row]), 1) for i in range(2)]
            total = k.shape[1]
            qpos = total - width + torch.arange(width, device="cuda")
            distance = qpos[:, None] - torch.arange(total, device="cuda")[None]
            mask = (distance >= 0) & (distance < window)
            with sdpa_kernel(SDPBackend.MATH):
                expected = F.scaled_dot_product_attention(q[row:row+1], k[None], v[None], attn_mask=mask, enable_gqa=True)
            torch.testing.assert_close(actual[row], expected[0].transpose(0, 1), atol=0.02, rtol=0.02)
            history[row] = [torch.cat((history[row][i], new[i][row, :, :kept[row]]), 1) for i in range(2)]
        lengths = [n + k for n, k in zip(lengths, kept)]
        cache.lengths = lengths.copy()
    assert max(lengths) - 300 > 2 * window  # compaction happened for real
