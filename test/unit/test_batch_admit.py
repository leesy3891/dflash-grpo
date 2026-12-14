"""``scheduler='admit'`` against the cacheless greedy reference, on the tiny fp32
models of test_batch_engine.

An admitted request is prefilled between two steps into a slot whose request
finished: its target KV and GDN state are copied into the slot's storage, its
prompt features enter the drafter's history through a one-row first call. A
wrong row anywhere changes a later token (target side) or what the drafter
proposes (drafter side), so the checks are token equality with greedy and
accepted-length equality with the static run.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=.:test/unit:<test_deps> python -m pytest -p no:cacheprovider test/unit/test_batch_admit.py -q
"""

import pytest
import torch

from dflash.batch import BatchEngine
from test_batch_engine import BLOCK, EOS, NUM_TOKENS, _draft, _reference, _target
from test_batch_evict import _natural

LENGTHS = (20, 23, 17, 26, 19, 22, 18)


def _prompts(seed=5):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(0, EOS, (n,), generator=generator) for n in LENGTHS]


def _check_records(result, prompts, rows):
    n = len(prompts)
    assert result["slots"] == rows and result["requests"] == n
    # Every request is in a first slot or admitted once after the first step, in order; one that ends
    # at its prefill (EOS first) before the first step gives its slot to the next at once.
    first = result["steps"][0]["slot_requests"]
    admitted = [a["request"] for a in result["admissions"]]
    assert admitted == sorted(admitted) and all(a["before_step"] > 0 for a in result["admissions"])
    assert not set(first) & set(admitted)
    for request in set(range(n)) - set(first) - set(admitted):
        assert len(result["tokens"][request]) == 1 and result["tokens"][request][0] == EOS
    sizes = [s["physical_rows"] for s in result["steps"]]
    last_admission = result["admissions"][-1]["before_step"] if admitted else 0
    # The batch keeps its size while requests wait, then shrinks (evict).
    assert all(size == rows for size in sizes[:last_admission + 1])
    assert sizes == sorted(sizes, reverse=True)
    for step in result["steps"]:
        assert len(step["active_rows"]) == n
        live = [r for r in step["slot_requests"] if step["active_rows"][r]]
        assert sum(step["active_rows"]) == len(live)
        assert step["actual_verify_tokens"] == step["physical_rows"] * step["nominal_verify_width"]
    assert result["e2e_s"] == pytest.approx(result["prefill_s"] + result["admit_prefill_s"] + result["decode_s"])
    assert result["decode_committed_output_tokens"] == sum(map(len, result["tokens"])) - n


@pytest.mark.parametrize("kind", ["qwen3", "qwen3.5"])
@pytest.mark.parametrize("sliding", [False, True])
@pytest.mark.parametrize("rows", [2, 3])
def test_admit_matches_greedy(kind, sliding, rows):
    target, draft = _target(kind), _draft(sliding)
    prompts = _prompts()
    reference = [_reference(target, p) for p in prompts]
    result = BatchEngine(target, draft, eos_ids=[EOS], scheduler="admit").run_batch(prompts, NUM_TOKENS, BLOCK,
                                                                                     rows=rows)
    assert result["tokens"] == reference
    # Lossless verification hides a wrong drafter history from the tokens; the accepted lengths show it.
    static = BatchEngine(target, draft, eos_ids=[EOS]).run_batch(prompts, NUM_TOKENS, BLOCK)
    assert result["kept"] == static["kept"]
    _check_records(result, prompts, rows)


@pytest.mark.parametrize("kind", ["qwen3", "qwen3.5"])
@pytest.mark.parametrize("block", [1, BLOCK])
def test_admit_natural_eos(kind, block):
    """Requests that stop at EOS free their slots early, in AR (block 1) and in DFlash."""
    target, draft = _target(kind), _draft(False)
    prompts = _prompts(seed=11)
    reference = [_natural(target, p, NUM_TOKENS) for p in prompts]
    result = BatchEngine(target, draft, eos_ids=[EOS], scheduler="admit").run_batch(
        prompts, NUM_TOKENS, block, natural_eos=True, rows=2)
    assert result["tokens"] == reference
    _check_records(result, prompts, 2)
    # Some admission follows a request that stopped at EOS during the decode.
    assert any(len(result["tokens"][a["replaced"]]) > 1 and result["tokens"][a["replaced"]][-1] == EOS
               for a in result["admissions"])


def test_admit_buckets_and_single_slot():
    """One slot: requests run one after another; buckets apply once nobody waits."""
    target, draft = _target("qwen3.5"), _draft(True)
    prompts = _prompts()[:4]
    reference = [_reference(target, p) for p in prompts]
    one = BatchEngine(target, draft, eos_ids=[EOS], scheduler="admit").run_batch(prompts, NUM_TOKENS, BLOCK, rows=1)
    assert one["tokens"] == reference and not one["compactions"]
    assert all(s["physical_rows"] == 1 for s in one["steps"])
    bucketed = BatchEngine(target, draft, eos_ids=[EOS], scheduler="admit", evict_buckets=(2, 4)).run_batch(
        prompts, NUM_TOKENS, BLOCK, rows=3)
    assert bucketed["tokens"] == reference
    assert {s["physical_rows"] for s in bucketed["steps"]} <= {3, 2}


def test_rows_need_admit():
    target, draft = _target("qwen3.5"), _draft(False)
    with pytest.raises(ValueError):
        BatchEngine(target, draft, eos_ids=[EOS], scheduler="evict").run_batch(_prompts(), NUM_TOKENS, BLOCK, rows=2)
    # All requests in the slots: admit is evict.
    prompts = _prompts()[:3]
    admit = BatchEngine(target, draft, eos_ids=[EOS], scheduler="admit").run_batch(prompts, NUM_TOKENS, BLOCK, rows=3)
    evict = BatchEngine(target, draft, eos_ids=[EOS], scheduler="evict").run_batch(prompts, NUM_TOKENS, BLOCK)
    assert admit["tokens"] == evict["tokens"] and admit["kept"] == evict["kept"] and not admit["admissions"]


def test_admitted_slot_state(monkeypatch):
    """Right after each admission the slot holds exactly a fresh prefill's target KV and GDN
    state, and the drafter history of a one-row first call. (The tiny model's outputs barely
    depend on the GDN state: zeroing every imported row's state changes 1 of 7 outputs.)"""
    from transformers import DynamicCache
    from dflash.batch import DraftCache
    target, draft = _target("qwen3.5"), _draft(True)
    prompts = _prompts()
    engine = BatchEngine(target, draft, eos_ids=[EOS], scheduler="admit")
    original, checked = engine._admit, []

    def admit(request, prompt, slot, cache, dc, tap, **kwargs):
        out = original(request, prompt, slot, cache, dc, tap, **kwargs)
        fresh = DynamicCache(config=target.config)
        target(input_ids=prompt[None], past_key_values=fresh, use_cache=True)
        n = len(prompt)
        for i, layer in enumerate(fresh.layers):
            if getattr(layer, "keys", None) is not None:
                for buf, ref in zip(cache.buffers[i], (layer.keys, layer.values)):
                    assert torch.equal(buf[slot, :, :n], ref[0])
            if hasattr(layer, "recurrent_states"):
                for name in ("conv_states", "recurrent_states"):
                    assert torch.equal(getattr(cache.layers[i], name)[0][slot], getattr(layer, name)[0][0])
        checked.append(request)
        return out

    context_checks = []
    original_context = engine._import_context

    def import_context(dc, slot, feature, anchor, width, capacity):
        original_context(dc, slot, feature, anchor, width, capacity)
        # The same first call alone: the slot's history must be its copy (row, window, length).
        reference = DraftCache(draft.config, [feature.shape[1]], capacity)
        reference.prepare_context([0], [feature.shape[1]], feature.shape[1], width)
        block = torch.full((1, width), draft.mask_token_id)
        block[0, 0] = anchor
        from dflash.model import _raw_input_embeddings
        draft(target_hidden=feature, noise_embedding=_raw_input_embeddings(target, block),
              position_ids=torch.arange(feature.shape[1] + width)[None], past_key_values=reference, use_cache=True)
        for i, buffers in reference.buffers.items():
            n = reference.stored[0] if reference.windows[i] else feature.shape[1]
            for dest, src in zip(dc.buffers[i], buffers):
                assert torch.equal(dest[slot, :, :n], src[0, :, :n])
        assert dc.stored[slot] == reference.stored[0]
        context_checks.append(slot)

    monkeypatch.setattr(engine, "_admit", admit)
    monkeypatch.setattr(engine, "_import_context", import_context)
    result = engine.run_batch(prompts, NUM_TOKENS, BLOCK, rows=3)
    assert checked == [a["request"] for a in result["admissions"]] and len(checked) == len(prompts) - 3
    assert len(context_checks) == len(checked)
