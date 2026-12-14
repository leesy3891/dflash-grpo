"""``scheduler='evict'`` against the cacheless greedy reference, on the tiny fp32
models of test_batch_engine.

Evicting a finished row moves the live rows' target KV, GDN conv/recurrent
state, draft KV and draft context to the front slots. A slot mix-up anywhere
changes a later token, so token-for-token equality with greedy is the check.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=.:test/unit:<test_deps> python -m pytest -p no:cacheprovider test/unit/test_batch_evict.py -q
"""

import pytest
import torch
from transformers import DynamicCache

from dflash.batch import BatchEngine, TargetCache
from test_batch_engine import BLOCK, EOS, NUM_TOKENS, _draft, _reference, _target

LENGTHS = (20, 23, 17, 26, 19)


@torch.no_grad()
def _natural(target, prompt, limit):
    """Greedy that stops after EOS (included), recomputing the whole sequence every token."""
    ids, out = prompt.clone(), []
    while len(out) < limit:
        token = target(input_ids=ids[None], use_cache=False).logits[0, -1].argmax()
        out.append(int(token))
        ids = torch.cat([ids, token[None]])
        if int(token) == EOS:
            break
    return out


def _prompts(seed=3):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(0, EOS, (n,), generator=generator) for n in LENGTHS]


@pytest.mark.parametrize("kind", ["qwen3", "qwen3.5"])
@pytest.mark.parametrize("sliding", [False, True])
@pytest.mark.parametrize("buckets", [None, (1, 2, 4)])
def test_evict_matches_greedy(kind, sliding, buckets):
    target, draft = _target(kind), _draft(sliding)
    prompts = _prompts()
    reference = [_reference(target, p) for p in prompts]
    engine = BatchEngine(target, draft, eos_ids=[EOS], scheduler="evict", evict_buckets=buckets)
    result = engine.run_batch(prompts, NUM_TOKENS, BLOCK)
    assert result["tokens"] == reference
    # Verification is lossless, so a misplaced draft KV or draft context row changes only what the
    # drafter proposes: the per-request accepted lengths must match the static run's too.
    static = BatchEngine(target, draft, eos_ids=[EOS]).run_batch(prompts, NUM_TOKENS, BLOCK)
    assert result["kept"] == static["kept"]
    # Rows accept different amounts, so they finish at different steps and leave.
    sizes = [s["physical_rows"] for s in result["steps"]]
    assert sizes[0] == len(prompts) and sizes[-1] < len(prompts) and sizes == sorted(sizes, reverse=True)
    assert result["compactions"] and any(c["moved_rows"] for c in result["compactions"])
    if buckets is not None:
        assert set(sizes) <= set(buckets) | {len(prompts)}
    # The records stay per request: a finished request has no live step after it ends.
    for step in result["steps"]:
        assert len(step["active_rows"]) == len(prompts)
        assert sum(step["active_rows"]) * BLOCK == step["active_verify_tokens"]
        assert step["actual_verify_tokens"] == step["physical_rows"] * BLOCK


@pytest.mark.parametrize("kind", ["qwen3", "qwen3.5"])
@pytest.mark.parametrize("block", [1, BLOCK])
def test_evict_natural_eos(kind, block):
    """Rows that stop at EOS leave early, in AR (block 1: the GDN state advances in the forward,
    finished rows frozen by length 0) and in DFlash."""
    target, draft = _target(kind), _draft(False)
    prompts = _prompts(seed=11)
    reference = [_natural(target, p, NUM_TOKENS) for p in prompts]
    static = BatchEngine(target, draft, eos_ids=[EOS]).run_batch(prompts, NUM_TOKENS, block, natural_eos=True)
    evict = BatchEngine(target, draft, eos_ids=[EOS], scheduler="evict").run_batch(
        prompts, NUM_TOKENS, block, natural_eos=True)
    assert static["tokens"] == reference and evict["tokens"] == reference
    if len({len(t) for t in reference}) > 1:
        assert evict["compactions"]


def test_static_records_unchanged():
    """The default scheduler adds no field and keeps B rows in every step."""
    target, draft = _target("qwen3.5"), _draft(False)
    result = BatchEngine(target, draft, eos_ids=[EOS]).run_batch(_prompts(), NUM_TOKENS, BLOCK)
    assert "scheduler" not in result and "compactions" not in result
    assert result["static_finished_rows"] == "computed_and_frozen"
    assert all("physical_rows" not in s and s["actual_verify_tokens"] == len(LENGTHS) * BLOCK
               for s in result["steps"])


def test_target_cache_compact_in_place():
    """Rows move to the front without a new allocation; every per-row list follows."""
    target = _target("qwen3.5")
    lengths = [5, 9, 7, 6]
    cache = TargetCache(target.config, lengths, 32)
    with torch.no_grad():
        for row, n in enumerate(lengths):
            prefill = DynamicCache(config=target.config)
            target(input_ids=torch.randint(0, EOS, (1, n), generator=torch.Generator().manual_seed(row)),
                   past_key_values=prefill, use_cache=True)
            cache.import_row(prefill, row)
    kv = {i: [b.clone() for b in bufs] for i, bufs in cache.buffers.items()}
    states = {i: (layer.conv_states[0].clone(), layer.recurrent_states[0].clone())
              for i, layer in enumerate(cache.layers) if hasattr(layer, "recurrent_states")}
    pointers = {i: bufs[0].data_ptr() for i, bufs in cache.buffers.items()}
    keep = [1, 3]
    cache.compact(keep)
    assert cache.lengths == [9, 6] and cache.write_lengths == [9, 6]
    for i, bufs in cache.buffers.items():
        assert bufs[0].data_ptr() == pointers[i] and bufs[0].shape[0] == 2
        for now, before in zip(bufs, kv[i]):
            assert torch.equal(now, before[keep])
    for i, (conv, recurrent) in states.items():
        assert torch.equal(cache.layers[i].conv_states[0], conv[keep])
        assert torch.equal(cache.layers[i].recurrent_states[0], recurrent[keep])
    with pytest.raises(ValueError):
        cache.compact([1, 0])


def test_graph_floor_on_moe(monkeypatch):
    """A MoE verify below the dispatch threshold takes the uncapturable small path: evict stops above it."""
    from types import SimpleNamespace
    from dflash import fastpath
    monkeypatch.setattr(fastpath, "MAX_DENSE_PAIRS", 256)
    monkeypatch.setattr(fastpath, "MOE_LARGE_KERNEL", "fused")
    rect = SimpleNamespace(graphs=True, top_k=8)
    assert BatchEngine._graph_floor(rect, 16, 16) == 2  # 16 tokens x 8 = 128 pairs < 256
    assert BatchEngine._graph_floor(rect, 6, 16) == 6  # 36 x 8 = 288
    assert BatchEngine._graph_floor(SimpleNamespace(graphs=True, top_k=None), 16, 16) == 1
    assert BatchEngine._graph_floor(None, 16, 16) == 1
    target, draft = _target("qwen3.5"), _draft(False)
    engine = BatchEngine(target, draft, eos_ids=[EOS], scheduler="evict")
    active = [True, False, False, False]
    assert engine._evict_rows([0, 1, 2, 3], active) == [0]
    assert engine._evict_rows([0, 1, 2, 3], active, floor=2) == [0, 1]
    assert engine._evict_rows([0, 1], active, floor=2) is None
