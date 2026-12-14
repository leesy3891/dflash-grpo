"""The batched engine against a cacheless greedy reference, on tiny random models.

fp32 on CPU, so any mismatch is a logic error rather than rounding: the ragged
per-row caches, the per-row masks, the draft's trash-slot padding, and the
gated-delta-rule rollback all have to be exact for DFlash to reproduce greedy
decoding token for token.

    CUDA_VISIBLE_DEVICES= python -m pytest test/unit/test_batch_engine.py -q
"""

import gc

import pytest
import torch
from transformers import Qwen3Config
from transformers.models.qwen3 import modeling_qwen3
from transformers.models.qwen3_5 import configuration_qwen3_5, modeling_qwen3_5

from dflash.batch import BatchEngine
from dflash.model import DFlashDraftModel

VOCAB, HIDDEN, EOS, MASK = 8, 64, 6, 7
NUM_TOKENS, BLOCK = 24, 4
COMMON = dict(
    vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=128,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    max_position_embeddings=512, initializer_range=0.2,
)


def _target(kind: str):
    torch.manual_seed(1)
    if kind == "qwen3":
        config = Qwen3Config(num_hidden_layers=4, **COMMON)
        return modeling_qwen3.Qwen3ForCausalLM(config).eval().float()
    config = configuration_qwen3_5.Qwen3_5TextConfig(
        num_hidden_layers=4,
        layer_types=["linear_attention", "full_attention"] * 2,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
        **COMMON,
    )
    return modeling_qwen3_5.Qwen3_5ForCausalLM(config).eval().float()


def _draft(sliding: bool):
    torch.manual_seed(2)
    config = Qwen3Config(
        num_hidden_layers=2,
        layer_types=["full_attention", "sliding_attention" if sliding else "full_attention"],
        use_sliding_window=sliding, sliding_window=8 if sliding else None,
        **COMMON,
    )
    config.num_target_layers = 4
    config.dflash_config = {"target_layer_ids": [0, 2], "mask_token_id": MASK, "block_size": BLOCK}
    draft = DFlashDraftModel(config).eval().float()
    if sliding:
        assert draft.layers[1].self_attn.sliding_window == 8
    return draft


@torch.no_grad()
def _reference(target, prompt: torch.Tensor) -> list[int]:
    """Greedy with EOS suppressed, recomputing the whole sequence every token."""
    ids, out = prompt.clone(), []
    for _ in range(NUM_TOKENS):
        logits = target(input_ids=ids[None], use_cache=False).logits[0, -1]
        logits[EOS] = float("-inf")
        token = logits.argmax()
        out.append(int(token))
        ids = torch.cat([ids, token[None]])
    return out


@pytest.mark.parametrize("kind", ["qwen3", "qwen3.5"])
@pytest.mark.parametrize("sliding", [False, True])
def test_batched_matches_greedy(kind, sliding):
    target, draft = _target(kind), _draft(sliding)
    generator = torch.Generator().manual_seed(3)
    prompts = [torch.randint(0, EOS, (n,), generator=generator) for n in (20, 23, 17)]
    engine = BatchEngine(target, draft, eos_ids=[EOS], draft_stages=False)
    reference = [_reference(target, p) for p in prompts]

    for block in (1, BLOCK):
        batched = engine.run_batch(prompts, NUM_TOKENS, block)
        assert batched["tokens"] == reference, f"B=3 block={block}"
        for prompt, expected in zip(prompts, reference):
            assert engine.run_batch([prompt], NUM_TOKENS, block)["tokens"] == [expected]
        if block > 1:
            # The test only exercises the ragged path if rows accept different
            # amounts; with an 8-token vocabulary random drafts often match.
            kept = [k for row in batched["kept"] for k in row]
            assert max(kept) > 1 and min(kept) == 1


def test_attend_mask_per_layer_kind():
    """Every layer of a step shares one meta dict, and the drafter mixes full
    and sliding layers of the same shape: each must still get its own mask.

    The engine test above cannot see this -- a wrong draft mask only lowers
    acceptance, and the target's verify keeps the output exact.
    """
    import torch.nn.functional as F

    from dflash.batch import attend
    from dflash.model import _attention_mask

    torch.manual_seed(0)
    rows, heads, kv_heads, q_len, dim, capacity, window = 3, 4, 2, 4, 16, 32, 8
    used = torch.tensor([20, 13, 27])
    query = torch.randn(rows, heads, q_len, dim)
    keys, values = torch.randn(2, rows, capacity, kv_heads, dim).unbind(0)
    meta = {}
    for causal, sliding in [(False, None), (True, window), (False, window), (True, None), (False, None)]:
        out = attend(query, keys, values, used, int(used.max()), causal=causal, window=sliding,
                     scale=dim ** -0.5, meta=meta)
        for row, n in enumerate(used.tolist()):
            k, v = (x[row, :n].transpose(0, 1)[None] for x in (keys, values))
            mask = _attention_mask(query[row:row + 1], k, is_causal=causal, sliding_window=sliding)
            expected = F.scaled_dot_product_attention(
                query[row:row + 1], k, v, attn_mask=mask, scale=dim ** -0.5, enable_gqa=True,
            )
            torch.testing.assert_close(out[row], expected[0].transpose(0, 1), atol=1e-5, rtol=1e-5,
                                       msg=f"causal={causal} window={sliding} row={row}")


@pytest.mark.parametrize("kind", ["qwen3", "qwen3.5"])
def test_caches_freed_by_refcount(kind):
    """A finished batch's caches must go without the cyclic GC.

    A reference cycle through them keeps one batch's KV and GDN state on the
    card until the collector happens to run, so the sweep's peak creeps up by
    that much per batch and a point that fits can run out of memory.
    """
    from dflash.batch import DraftCache, TargetCache

    target, draft = _target(kind), _draft(False)
    engine = BatchEngine(target, draft, eos_ids=[EOS], draft_stages=False)
    prompt = torch.randint(0, EOS, (20,), generator=torch.Generator().manual_seed(3))
    gc.collect()
    gc.disable()
    try:
        for block in (1, BLOCK):
            engine.run_batch([prompt], NUM_TOKENS, block)
        alive = [type(o).__name__ for o in gc.get_objects() if isinstance(o, (TargetCache, DraftCache))]
    finally:
        gc.enable()
    assert not alive, alive


def test_target_cache_write_positions_once_per_step():
    """Every attention layer of a step writes at positions built once (per device, stored lengths and
    width): a host list sent to the device per layer is a blocking copy per layer. prepare() starts over."""
    from transformers import DynamicCache

    from dflash.batch import TargetCache

    target = _target("qwen3")
    lengths = [5, 9]
    cache = TargetCache(target.config, lengths, 32)
    with torch.no_grad():
        for row, n in enumerate(lengths):
            prefill = DynamicCache(config=target.config)
            target(input_ids=torch.randint(0, EOS, (1, n)), past_key_values=prefill, use_cache=True)
            cache.import_row(prefill, row)
        cache.prepare(lengths, 4)
        target(input_ids=torch.ones(2, 4, dtype=torch.long),
               position_ids=torch.tensor(lengths)[:, None] + torch.arange(4),
               past_key_values=cache, attention_mask=cache.masks("cpu", target.config.layer_types), use_cache=True)
    assert len(cache.buffers) > 1 and list(cache.write_positions) == [("cpu", (5, 9), 4)]
    assert cache.write_positions["cpu", (5, 9), 4].tolist() == [[5, 6, 7, 8], [9, 10, 11, 12]]
    cache.prepare([6, 9], 4)
    assert not cache.write_positions
