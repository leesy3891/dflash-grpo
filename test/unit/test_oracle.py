"""Oracle-cutoff split verify against the full-width engine.

CPU tests run the tiny fp32 Qwen3 / Qwen3.5 models of test_batch_engine, so a
difference is a logic error rather than rounding. A scripted drafter fixes
the draft blocks, which makes every cutoff case reachable on purpose: accept
nothing, accept everything, mixed cutoffs within one step, EOS inside the
accepted prefix or as the correction, the output cap, finished rows.

    CUDA_VISIBLE_DEVICES= python -m pytest test/unit/test_oracle.py -q
"""
import copy
from contextlib import nullcontext

import pytest
import torch

from test_batch_engine import COMMON, EOS, VOCAB, _draft, _target

from dflash import batch_gdn, fastpath
from dflash.batch import BatchEngine
from dflash.oracle import (OracleBatchEngine, OracleMismatch, TraceCollector, TraceCursor, compatible,
                           load_trace, write_trace)
from dflash.verify_split import Layout, exit_layer

PROMPT_LENGTHS = (20, 23, 17)
# With natural EOS these prompts end at different points: right after the
# prefill, mid-generation, or at the cap (tiny models of test_batch_engine).
NATURAL_LENGTHS, NATURAL_SEED = (20, 23, 17, 9, 30, 6, 7, 8), 8


def _make_target(kind):
    """test_batch_engine's tiny targets, plus a Qwen3.5-MoE one (GDN + sparse MoE with shared expert)."""
    if kind != "qwen3.5-moe":
        return _target(kind)
    from transformers.models.qwen3_5_moe import configuration_qwen3_5_moe, modeling_qwen3_5_moe
    torch.manual_seed(1)
    config = configuration_qwen3_5_moe.Qwen3_5MoeTextConfig(
        num_hidden_layers=4, layer_types=["linear_attention", "full_attention"] * 2,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32,
        shared_expert_intermediate_size=32, **{k: v for k, v in COMMON.items() if k != "intermediate_size"})
    return modeling_qwen3_5_moe.Qwen3_5MoeForCausalLM(config).eval().float()


KINDS = ["qwen3", "qwen3.5", "qwen3.5-moe"]


def _prompts(lengths=PROMPT_LENGTHS, seed=3):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(0, EOS, (n,), generator=generator) for n in lengths]


class ScriptedDraft(torch.nn.Module):
    """Stands in for the drafter: proposes ``script(row, anchor_index, count)``.

    The anchor's output index comes from the noise block's position ids.
    """

    def __init__(self, base, prompt_lengths, script):
        super().__init__()
        self.config, self.mask_token_id = base.config, base.mask_token_id
        self.target_layer_ids = base.target_layer_ids
        self.prompt_lengths, self.script = list(prompt_lengths), script
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, target_hidden, noise_embedding, position_ids, past_key_values, use_cache):
        self.starts = (position_ids[:, -noise_embedding.shape[1]] - torch.tensor(self.prompt_lengths)).tolist()
        return noise_embedding.new_zeros(noise_embedding.shape)

    def compute_logits(self, hidden, head):
        rows, count = hidden.shape[:2]
        logits = torch.full((rows, count, VOCAB), -1.0)
        for row, start in enumerate(self.starts):
            for j, token in enumerate(self.script(row, start, count)):
                logits[row, j, token] = 1.0
        return logits


def _scripts(reference):
    """Row 0 always right (accepts all), row 1 always wrong (accepts none), row 2 right for a varying prefix."""
    def wrong(token):
        return (token + 1) % EOS

    def script(row, start, count):
        truth = reference[row][start + 1:start + 1 + count]
        truth = truth + [0] * (count - len(truth))
        if row == 0:
            return truth
        if row == 1:
            return [wrong(truth[0])] + truth[1:]
        cut = start % (count + 1)
        return truth[:cut] + [wrong(t) for t in truth[cut:cut + 1]] + truth[cut + 1:]
    return script


def _engines(kind, exit_at=2, scripted=None, natural=False, cap=24, lengths=None):
    target = _make_target(kind)
    if lengths is None:
        lengths = NATURAL_LENGTHS if natural else PROMPT_LENGTHS
    prompts = _prompts(lengths, NATURAL_SEED if natural else 3)
    reference = BatchEngine(target, None, eos_ids=[EOS]).run_batch(prompts, cap, 1, natural_eos=natural)["tokens"]
    draft = _draft(False)
    if scripted:
        draft = ScriptedDraft(draft, lengths, _scripts(reference))
    baseline = BatchEngine(target, draft, eos_ids=[EOS])
    oracle = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=exit_at)
    return prompts, reference, baseline, oracle


def _replay(oracle, prompts, cap, block, natural, validation="strict", trace=None):
    collector = TraceCollector()
    full = oracle.run_batch(prompts, cap, block, natural_eos=natural, collector=collector)
    trace = trace or full["trace"]
    return full, trace, oracle.run_batch(prompts, cap, block, natural_eos=natural, verify="split",
                                         cutoffs=TraceCursor(trace, block, validation))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("exit_at", [1, 2, 3])
@pytest.mark.parametrize("natural", [False, True])
def test_ar_full_split_and_oracle_agree(kind, exit_at, natural):
    """AR, the baseline engine, collect, split control and oracle replay: one greedy output."""
    prompts, reference, baseline, oracle = _engines(kind, exit_at, natural=natural)
    block = 5
    expected = baseline.run_batch(prompts, 24, block, natural_eos=natural)
    assert expected["tokens"] == reference
    full, trace, replay = _replay(oracle, prompts, 24, block, natural)
    control = oracle.run_batch(prompts, 24, block, natural_eos=natural, verify="split")
    minimal = oracle.run_batch(prompts, 24, block, natural_eos=natural, verify="split",
                               cutoffs=TraceCursor(trace, block, "minimal"))
    for result in (full, control, replay, minimal):
        assert result["tokens"] == reference
        assert result["kept"] == expected["kept"]
    assert [s["raw_acceptance"] for s in control["steps"]] == [s["raw_acceptance"] for s in full["steps"]]
    # The replay's suffix ran on the retained prefix only.
    for step, label in zip(replay["steps"], trace["steps"]):
        widths = [k if a else block for k, a in zip(label["keep"], label["active"])]
        assert step["verify_widths"] == widths
        assert step["back_physical_tokens"] == sum(widths)
        assert step["front_physical_tokens"] == len(prompts) * block
    assert any(s["back_physical_tokens"] < s["front_physical_tokens"] for s in replay["steps"])
    assert all(s["back_physical_tokens"] == s["front_physical_tokens"] for s in control["steps"])


@pytest.mark.parametrize("kind", KINDS)
def test_cutoff_boundaries_in_one_batch(kind):
    """A=0, A=q-1 and intermediate cutoffs, in the same steps."""
    prompts, reference, _, oracle = _engines(kind, scripted=True, cap=30)
    block = 6
    full, trace, replay = _replay(oracle, prompts, 30, block, False)
    assert replay["tokens"] == full["tokens"] == reference
    labels = [s["raw_acceptance"] for s in trace["steps"]]
    seen = {a for step in labels for a in step if a is not None}
    assert 0 in seen and block - 1 in seen and seen & set(range(1, block - 1))
    assert any(len({a for a in step if a is not None}) == 3 for step in labels)
    # Rows that accepted everything verified the whole block; rows that accepted
    # nothing verified the anchor alone.
    widths = [w for s in replay["steps"] for w, a in zip(s["verify_widths"], s["active_rows"]) if a]
    assert min(widths) == 1 and max(widths) == block


@pytest.mark.parametrize("kind", KINDS)
def test_eos_cap_and_finished_rows(kind):
    """EOS inside the accepted prefix, EOS as correction, cap clipping, rows ending early."""
    prompts, reference, baseline, oracle = _engines(kind, scripted=True, natural=True, cap=14)
    block = 6
    full, trace, replay = _replay(oracle, prompts, 14, block, True)
    assert replay["tokens"] == full["tokens"] == reference
    steps = trace["steps"]
    clipped = [(k, c) for s in steps for k, c, a in zip(s["keep"], s["committed"], s["active"]) if a and c < k]
    assert clipped, "no EOS/cap clipping happened"
    assert any(not all(s["active"]) and any(s["active"]) for s in steps), "no step with finished and live rows"
    ended = [tokens[-1] == EOS for tokens in reference]
    assert any(ended) and not all(ended)
    # Finished rows keep the full physical width (computed_and_frozen).
    for s in replay["steps"]:
        for w, a in zip(s["verify_widths"], s["active_rows"]):
            assert a or w == block
        assert s["finished_row_tokens"] == block * (len(prompts) - sum(s["active_rows"]))


class _Snapshots:
    """Observer: KV, GDN state and next draft features after every step."""

    def __init__(self):
        self.steps, self.kept, self.step, self.active_rows = [], None, None, None

    def phase(self, name, **_):
        return nullcontext()

    def committed(self, step, kept, width, active):
        self.kept = list(kept)

    def memory(self, cache, dc, selected, hidden, transaction, phase="after_rollback"):
        if phase != "after_rollback":
            return
        snap = {}
        for layer, buffers in cache.buffers.items():
            snap[("kv", layer)] = [torch.cat([b[row, :, :n] for b in buffers]) for row, n in enumerate(cache.lengths)]
        for index, layer in enumerate(cache.layers):
            if hasattr(layer, "recurrent_states") and layer.recurrent_states[0] is not None:
                snap[("gdn", index)] = [layer.recurrent_states[0].clone(), layer.conv_states[0].clone()]
        snap["features"] = [hidden[row, :n].clone() for row, n in enumerate(self.kept)]
        self.steps.append(snap)


@pytest.mark.parametrize("kind", KINDS)
def test_state_after_every_step_matches_full(kind):
    """Not only the first logits: KV, GDN recurrent/conv state and the next features, every step."""
    prompts, reference, baseline, oracle = _engines(kind, scripted=True, cap=30)
    block = 6
    runs = {}
    for name, engine, options in (("baseline", baseline, {}), ("full", oracle, {}),
                                  ("split", oracle, dict(verify="split"))):
        engine.observer = _Snapshots()
        runs[name] = (engine.run_batch(prompts, 30, block, **options), engine.observer.steps)
        engine.observer = None
    trace_run = oracle.run_batch(prompts, 30, block, collector=TraceCollector())
    oracle.observer = _Snapshots()
    runs["oracle"] = (oracle.run_batch(prompts, 30, block, verify="split",
                                       cutoffs=TraceCursor(trace_run["trace"], block, "strict")), oracle.observer.steps)
    oracle.observer = None
    reference_steps = runs["baseline"][1]
    assert len(reference_steps) > 3
    for name, (result, steps) in runs.items():
        assert result["tokens"] == reference, name
        assert len(steps) == len(reference_steps), name
        for t, (mine, expected) in enumerate(zip(steps, reference_steps)):
            assert mine.keys() == expected.keys()
            for key in expected:
                for a, b in zip(mine[key], expected[key]):
                    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5, msg=f"{name} step {t} {key}")


@pytest.mark.parametrize("kind", KINDS)
def test_suffix_work_is_removed_not_masked(kind):
    """Suffix MLP and GDN projections see sum(widths) tokens; the GDN recurrence runs each row's width."""
    prompts, reference, _, oracle = _engines(kind, exit_at=2, scripted=True, cap=30)
    block = 6
    trace = oracle.run_batch(prompts, 30, block, collector=TraceCollector())["trace"]
    seen, lengths = [], []
    layers = oracle.executor.layers
    hooks = [layer.mlp.register_forward_pre_hook(
        lambda module, args, index=i: seen.append((index, args[0].shape[:-1].numel()))) for i, layer in enumerate(layers)]
    original = batch_gdn.recurrence

    def recording(*args, **kwargs):
        if kwargs.get("output", True) and kwargs.get("lengths") is not None:
            lengths.append(kwargs["lengths"].tolist())
        return original(*args, **kwargs)
    batch_gdn.recurrence = recording
    try:
        replay = oracle.run_batch(prompts, 30, block, verify="split", cutoffs=TraceCursor(trace, block, "minimal"))
    finally:
        batch_gdn.recurrence = original
        for hook in hooks:
            hook.remove()
    decode = seen[len(prompts) * len(layers):]  # after the per-row prefills
    assert len(decode) == len(replay["steps"]) * len(layers)
    for t, s in enumerate(replay["steps"]):
        calls = decode[t * len(layers):(t + 1) * len(layers)]
        for index, tokens in calls:
            expected = s["front_physical_tokens"] if index < oracle.executor.exit_layer else s["back_physical_tokens"]
            assert tokens == expected, (t, index)
    if kind != "qwen3":
        suffix_gdn = oracle.executor.counts()["gdn"]["suffix"]
        assert lengths == [s["verify_widths"] for s in replay["steps"] for _ in range(suffix_gdn)]
    else:
        assert not lengths
    assert sum(s["back_physical_tokens"] for s in replay["steps"]) < sum(s["front_physical_tokens"] for s in replay["steps"])


def test_hooks_and_mixers_are_restored():
    """After a split forward the model is the stock one: a full run reproduces itself."""
    prompts, reference, baseline, oracle = _engines("qwen3.5", exit_at=1)
    oracle.run_batch(prompts, 12, 5, verify="split")
    for layer in oracle.executor.layers:
        assert not layer._forward_pre_hooks
        mixer = getattr(layer, "linear_attn", None)
        assert mixer is None or "forward" not in mixer.__dict__
    assert not oracle.executor.norm._forward_pre_hooks
    assert batch_gdn._active is None
    assert baseline.run_batch(prompts, 24, 5)["tokens"] == reference


def _mismatch(oracle, prompts, trace, block=5, validation="strict"):
    with pytest.raises(OracleMismatch) as info:
        oracle.run_batch(prompts, 24, block, verify="split", cutoffs=TraceCursor(trace, block, validation))
    return info.value.kind


@pytest.mark.parametrize("validation", ["strict", "minimal"])
def test_trace_mismatches_invalidate_the_run(validation):
    prompts, reference, _, oracle = _engines("qwen3.5", scripted=True)
    block = 5
    trace = oracle.run_batch(prompts, 24, block, collector=TraceCollector())["trace"]
    assert oracle.run_batch(prompts, 24, block, verify="split",
                            cutoffs=TraceCursor(trace, block, validation))["tokens"] == reference

    def edited(edit):
        copy_ = copy.deepcopy(trace)
        edit(copy_)
        return copy_

    # Row order / documents: the group's prompt hashes.
    assert _mismatch(oracle, prompts[::-1], trace, block, validation) == "prompt_identity"
    # A draft block that differs from the candidate's.
    assert _mismatch(oracle, prompts, edited(lambda t: t["steps"][2]["block"][1].__setitem__(2, 7 - t["steps"][2]["block"][1][2])),
                     block, validation) == "draft_block"
    # Too short.
    assert _mismatch(oracle, prompts, edited(lambda t: t["steps"].__delitem__(slice(3, None))),
                     block, validation) == "trace_exhausted"
    # Too long.
    assert _mismatch(oracle, prompts, edited(lambda t: t["steps"].append(copy.deepcopy(t["steps"][-1]))),
                     block, validation) == "trace_length"
    # Identity of a step.
    assert _mismatch(oracle, prompts, edited(lambda t: t["steps"][1]["lengths"].__setitem__(0, 0)),
                     block, validation) == "logical_lengths"
    assert _mismatch(oracle, prompts, edited(lambda t: t["steps"][1]["anchor"].__setitem__(2, (t["steps"][1]["anchor"][2] + 1) % VOCAB)),
                     block, validation) == "anchor"

    # A cutoff the candidate's own logits do not support: too long and too short.
    def relabel(delta):
        def edit(t):
            for s in t["steps"]:
                for row, a in enumerate(s["raw_acceptance"]):
                    if a is not None and 0 <= a + delta <= block - 1:
                        s["raw_acceptance"][row] += delta
                        s["keep"][row] += delta
                        return
        return edit
    assert _mismatch(oracle, prompts, edited(relabel(+1)), block, validation) == "acceptance"
    assert _mismatch(oracle, prompts, edited(relabel(-1)), block, validation) == "acceptance"
    # Reference output differs at the end only (caught after the timed run).
    if validation == "minimal":
        assert _mismatch(oracle, prompts, edited(lambda t: t["reference_tokens"][0].__setitem__(-1, (t["reference_tokens"][0][-1] + 1) % VOCAB)),
                         block, validation) == "final_output"
    else:
        assert _mismatch(oracle, prompts, edited(lambda t: t["steps"][1]["prefix_fp"].__setitem__(0, "0" * 16)),
                         block, validation) == "committed_prefix"
        assert _mismatch(oracle, prompts, edited(lambda t: t["steps"][1]["committed_tokens"][0].append(0)),
                         block, validation) == "commit"


def test_groups_and_repeats_use_fresh_cursors():
    """Warmup, repeats and groups: one trace per group, a new cursor per run; groups never mix."""
    _, _, _, oracle = _engines("qwen3", scripted=False)
    groups = [_prompts((20, 23), seed=3), _prompts((17, 25), seed=4)]
    traces = [oracle.run_batch(g, 16, 5, collector=TraceCollector())["trace"] for g in groups]
    for _ in range(2):  # warmup, then a repeat
        for g, t in zip(groups, traces):
            result = oracle.run_batch(g, 16, 5, verify="split", cutoffs=TraceCursor(t, 5, "minimal"))
            assert result["tokens"] == t["reference_tokens"]
    assert _mismatch(oracle, groups[0], traces[1]) == "prompt_identity"


def test_trace_file_round_trip_and_compatibility(tmp_path):
    payload = dict(schema="dflash.oracle_trace/1", manifest=dict(identity=dict(a=1)), groups=[dict(steps=[])])
    first = write_trace(tmp_path / "t.json.gz", payload)
    second = write_trace(tmp_path / "u.json.gz", payload)
    assert first == second  # content-addressed: no gzip timestamp
    loaded, artifact, seconds = load_trace(tmp_path / "t.json.gz")
    assert loaded == payload and artifact == first and seconds >= 0
    current = dict(model="m", batch_size=2, source_sha256={"batch.py": "x", "verify_split.py": "y", "oracle.py": "z"})
    assert not compatible(current, current)
    changed_replay_only = dict(current, source_sha256=dict(current["source_sha256"], **{"verify_split.py": "w"}))
    assert not compatible(current, changed_replay_only)
    changed_reference = dict(current, source_sha256=dict(current["source_sha256"], **{"batch.py": "w"}))
    assert compatible(current, changed_reference) == {"source_sha256": ["batch.py"]}
    assert "batch_size" in compatible(current, dict(current, batch_size=4))
    with pytest.raises(FileNotFoundError):
        load_trace(tmp_path / "missing.json.gz")


def test_layout_and_exit_layer():
    layout = Layout([1, 3, 2], 4, [10, 20, 30], [5, 6, 7])
    assert layout.tokens == 6 and layout.offsets == [0, 1, 4, 6] and layout.max_width == 3
    fields = layout.on("cpu")
    assert fields.flat.tolist() == [0, 4, 5, 6, 8, 9]
    assert fields.pos_full.tolist() == [10, 20, 21, 22, 30, 31]
    assert fields.pos_sliding.tolist() == [5, 6, 7, 8, 7, 8]
    hidden = torch.arange(12.).view(3, 4, 1)
    assert layout.compact(hidden)[0, :, 0].tolist() == [0, 4, 5, 6, 8, 9]
    assert layout.expand(layout.compact(hidden))[:, :, 0].tolist() == [[0, 0, 0, 0], [4, 5, 6, 0], [8, 9, 0, 0]]
    with pytest.raises(ValueError):
        Layout([0, 2], 4, [1, 1])
    # floor(L / N): 32 -> 10 and 40 -> 13 where a ceiling would give 11 and 14.
    assert [exit_layer(n, n=3) for n in (30, 32, 36, 40)] == [10, 10, 12, 13]
    assert [exit_layer(32, n=n) for n in (2, 4, 31)] == [16, 8, 1]
    assert exit_layer(32, layer=8) == 8
    for bad in (dict(n=3, layer=3), dict(), dict(layer=32), dict(layer=0), dict(n=1), dict(n=33), dict(n=0),
                dict(n=3.0), dict(n=1 / 3), dict(n=True)):
        with pytest.raises(ValueError):
            exit_layer(32, **bad)


def test_engine_refuses_unsupported_combinations():
    target, draft = _target("qwen3.5"), _draft(False)
    with pytest.raises(NotImplementedError):
        OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=2, gdn_rollback="snapshot")
    engine = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=2)
    prompts = _prompts()
    with pytest.raises(ValueError):
        engine.run_batch(prompts, 8, 1, verify="split")  # AR has no cutoff
    with pytest.raises(ValueError):
        engine.run_batch(prompts, 8, 4, verify="split", collector=TraceCollector())
    with pytest.raises(ValueError):
        engine.run_batch(prompts, 8, 4, cutoffs=object())
    with pytest.raises(ValueError):
        OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=4)


def test_phase_sync_diagnostic_marks():
    prompts, reference, _, oracle = _engines("qwen3.5", exit_at=2)
    for verify in ("full", "split"):
        result = oracle.run_batch(prompts, 24, 5, verify=verify, phase_sync=True, max_steps=3)
        assert len(result["steps"]) == 3 and result["truncated_at_steps"] == 3
        names = set(result["steps"][1]["phase_s"])
        assert {"draft", "front_forward", "back_forward", "final_head", "commit", "feature_repack"} <= names
        assert ("compact" in names) == (verify == "split")



# --- Method B: a full-width teacher verify per step supplies the cutoffs -------------------------

def _observed(engine, prompts, cap, block, **options):
    engine.observer = _Snapshots()
    try:
        return engine.run_batch(prompts, cap, block, **options), engine.observer.steps
    finally:
        engine.observer = None


def _assert_bitwise(steps, reference, name):
    assert len(steps) == len(reference), name
    for t, (mine, expected) in enumerate(zip(steps, reference)):
        assert mine.keys() == expected.keys()
        for key in expected:
            for a, b in zip(mine[key], expected[key]):
                assert torch.equal(a, b), f"{name} step {t} {key}"


@pytest.mark.parametrize("kind", KINDS)
def test_teacher_leaves_the_state_as_it_was(kind):
    """The teacher's forward is undone: with it, the control and the cutoff run are bitwise the runs without it."""
    prompts, reference, _, oracle = _engines(kind, scripted=True, cap=30)
    block = 6
    split, split_state = _observed(oracle, prompts, 30, block, verify="split")
    control, control_state = _observed(oracle, prompts, 30, block, verify="split", teacher="control")
    trace = oracle.run_batch(prompts, 30, block, collector=TraceCollector())["trace"]
    replay, replay_state = _observed(oracle, prompts, 30, block, verify="split",
                                     cutoffs=TraceCursor(trace, block, "strict"))
    cutoff, cutoff_state = _observed(oracle, prompts, 30, block, verify="split", teacher="cutoff")
    _assert_bitwise(control_state, split_state, "control")
    _assert_bitwise(cutoff_state, replay_state, "cutoff")
    for result in (split, control, replay, cutoff):
        assert result["tokens"] == reference
    assert [s["verify_widths"] for s in cutoff["steps"]] == [s["verify_widths"] for s in replay["steps"]]
    assert [s["teacher_acceptance"] for s in cutoff["steps"]] == [s["raw_acceptance"] for s in trace["steps"]]
    assert all(s["back_physical_tokens"] == s["front_physical_tokens"] for s in control["steps"])
    assert any(s["back_physical_tokens"] < s["front_physical_tokens"] for s in cutoff["steps"])
    for result in (control, cutoff):
        counts = result["label_agreement_counts"]
        assert counts["equal"] == sum(sum(s["active_rows"]) for s in result["steps"]) and counts["equal"] > 0


@pytest.mark.parametrize("kind", KINDS)
def test_teacher_time_and_kernels_are_kept_apart(kind):
    """decode_s and the timestamps exclude the teacher; its kernel calls are not in the coverage counters."""
    prompts, reference, _, oracle = _engines(kind, cap=24)
    fastpath.counters.clear()
    split = oracle.run_batch(prompts, 24, 5, verify="split")
    alone = dict(fastpath.counters)
    fastpath.counters.clear()
    result = oracle.run_batch(prompts, 24, 5, verify="split", teacher="cutoff")
    steps = result["steps"]
    excluded = result["oracle_teacher_excluded_s"]
    assert excluded > 0 and excluded == pytest.approx(sum(s["oracle_teacher_s"] for s in steps))
    assert result["wall_decode_s"] - result["decode_s"] == pytest.approx(excluded)
    assert result["wall_e2e_s"] - result["e2e_s"] == pytest.approx(excluded)
    assert result["decode_tok_s"] == pytest.approx(result["decode_committed_output_tokens"] / result["decode_s"])
    for stamps in result["output_timestamps_s"]:
        assert stamps == sorted(stamps) and stamps[-1] <= result["e2e_s"] + 1e-9
    gdn_layers = sum(kind == "linear_attention" for kind in oracle.config.layer_types)
    assert result["teacher_fastpath_counters"].get("gdn:batch_recurrent", 0) == len(steps) * gdn_layers
    # The coverage counters see the candidate's split verify only.
    front_gdn = oracle.executor.counts()["gdn"]["front"]
    assert fastpath.counters.get("gdn:batch_recurrent", 0) == len(steps) * front_gdn
    assert split["tokens"] == result["tokens"] == reference
    assert "gdn:batch_recurrent" not in alone or alone["gdn:batch_recurrent"] == len(split["steps"]) * front_gdn


@pytest.mark.parametrize("kind", ["qwen3", "qwen3.5"])
@pytest.mark.parametrize("shift", [-1, 1])
def test_wrong_teacher_labels_are_counted_not_forced(kind, shift):
    """A label one short ('past') or one long ('shorter') changes only the work: the candidate commits its
    own greedy check, so the output stays the greedy output."""
    prompts, reference, _, oracle = _engines(kind, scripted=True, cap=30)
    block = 6
    original = oracle._teacher

    def shifted(block_ids, positions, cache, natural_eos, audit=False):
        taught = original(block_ids, positions, cache, natural_eos, audit)
        taught.matches = [min(max(m + shift, 0), block - 1) for m in taught.matches]
        return taught
    oracle._teacher = shifted
    try:
        result = oracle.run_batch(prompts, 30, block, verify="split", teacher="cutoff")
    finally:
        del oracle._teacher
    assert result["tokens"] == reference
    counts = result["label_agreement_counts"]
    assert counts["past" if shift < 0 else "shorter"] > 0
    assert counts["longer"] == 0


def test_teacher_refuses_other_paths():
    prompts, _, _, oracle = _engines("qwen3.5")
    for options in (dict(teacher="cutoff"), dict(verify="split", teacher="oracle"),
                    dict(verify="split", teacher="cutoff", cutoffs=TraceCursor({"steps": []}, 5, "strict")),
                    dict(teacher="control", collector=TraceCollector())):
        with pytest.raises(ValueError):
            oracle.run_batch(prompts, 8, 5, **options)


# --- CUDA: the paged/ragged kernels, Gemma-4 sliding + wide heads, Qwen3.5 GDN in bf16 -----------

def _gemma(device):
    from transformers.models.gemma4 import configuration_gemma4, modeling_gemma4
    torch.manual_seed(5)
    config = configuration_gemma4.Gemma4TextConfig(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=96, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, global_head_dim=288,
        num_global_key_value_heads=1, attention_k_eq_v=True, sliding_window=8,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"] * 2,
        hidden_size_per_layer_input=0, vocab_size_per_layer_input=VOCAB,
        enable_moe_block=True, num_experts=8, top_k_experts=2, moe_intermediate_size=32,
        final_logit_softcapping=30.0, max_position_embeddings=512, initializer_range=0.2,
        pad_token_id=0, eos_token_id=EOS, bos_token_id=2)
    return modeling_gemma4.Gemma4ForCausalLM(config).eval().to(device, torch.bfloat16)


def _cuda_pair(kind):
    from dflash.model import DFlashDraftModel
    from transformers import Qwen3Config
    device = "cuda"
    if kind == "gemma4":
        target, layers = _gemma(device), 6
    else:
        target, layers = _target(kind).to(device, torch.bfloat16), 4
    fastpath.install(target)
    torch.manual_seed(2)
    config = Qwen3Config(num_hidden_layers=2, layer_types=["full_attention", "sliding_attention"],
                         use_sliding_window=True, sliding_window=8, **COMMON)
    config.num_target_layers = layers
    config.dflash_config = {"target_layer_ids": [0, layers - 2], "mask_token_id": 7, "block_size": 6}
    draft = DFlashDraftModel(config).eval().to(device, torch.bfloat16)
    return target, draft


@pytest.mark.skipif(not torch.cuda.is_available(), reason="paged/ragged CUDA kernels")
@pytest.mark.parametrize("kind", ["qwen3", "qwen3.5", "gemma4"])
def test_cuda_split_control_and_oracle(kind):
    """bf16 on the real kernels. Split control vs full: kernel coverage and
    tokens; oracle replay must either reproduce the trace or report a mismatch."""
    target, draft = _cuda_pair(kind)
    generator = torch.Generator().manual_seed(9)
    prompts = [torch.randint(0, EOS, (n,), generator=generator) for n in (20, 37, 9, 28)]
    block, cap = 6, 40  # past two sliding windows of 8: compaction runs
    engine = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=3 if kind == "gemma4" else 2)
    baseline = BatchEngine(target, draft, eos_ids=[EOS]).run_batch(prompts, cap, block)
    fastpath.counters.clear()
    full = engine.run_batch(prompts, cap, block, collector=TraceCollector())
    assert full["tokens"] == baseline["tokens"]
    fastpath.counters.clear()
    control = engine.run_batch(prompts, cap, block, verify="split")
    steps = len(control["steps"])
    counts = engine.executor.counts()
    c = fastpath.counters
    assert c.get("attention:flash_ragged_target", 0) + c.get("attention:masked_ragged_target", 0) == steps * counts["attention"]["suffix"]
    assert c.get("attention:masked_ragged_target", 0) == steps * counts["wide_attention"]["suffix"]
    assert c.get("gdn:packed_suffix_recurrent", 0) == steps * counts["gdn"]["suffix"]
    if kind == "gemma4":
        assert counts["wide_attention"]["suffix"] and counts["moe"]["suffix"]
    assert control["tokens"] == baseline["tokens"]
    try:
        replay = engine.run_batch(prompts, cap, block, verify="split",
                                  cutoffs=TraceCursor(full["trace"], block, "strict"))
    except OracleMismatch as exc:
        pytest.skip(f"bf16 replay left the trace ({exc.kind} at step {exc.step}); reported, not forced")
    assert replay["tokens"] == baseline["tokens"]
    assert any(s["back_physical_tokens"] < s["front_physical_tokens"] for s in replay["steps"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="paged/ragged CUDA kernels")
@pytest.mark.parametrize("kind", ["qwen3", "qwen3.5", "gemma4"])
def test_cuda_teacher_control_and_cutoff(kind):
    """bf16: the teacher's forward is undone (control = split control token for token), its kernels stay
    out of the coverage counters, and a cutoff run completes on its own trajectory."""
    target, draft = _cuda_pair(kind)
    generator = torch.Generator().manual_seed(9)
    prompts = [torch.randint(0, EOS, (n,), generator=generator) for n in (20, 37, 9, 28)]
    block, cap = 6, 40
    engine = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=3 if kind == "gemma4" else 2)
    split = engine.run_batch(prompts, cap, block, verify="split")
    fastpath.counters.clear()
    control = engine.run_batch(prompts, cap, block, verify="split", teacher="control")
    steps = len(control["steps"])
    counts = engine.executor.counts()
    c = fastpath.counters
    assert c.get("attention:flash_ragged_target", 0) + c.get("attention:masked_ragged_target", 0) == steps * counts["attention"]["suffix"]
    assert c.get("gdn:packed_suffix_recurrent", 0) == steps * counts["gdn"]["suffix"]
    attention = sum(k != "linear_attention" for k in engine.config.layer_types)
    t = control["teacher_fastpath_counters"]
    assert t.get("attention:flash_paged_target", 0) + t.get("attention:masked_paged_target", 0) == steps * attention
    assert control["tokens"] == split["tokens"]
    assert control["label_agreement_counts"]["equal"] == sum(sum(s["active_rows"]) for s in control["steps"])
    cutoff = engine.run_batch(prompts, cap, block, verify="split", teacher="cutoff")
    assert all(len(t) == cap or t[-1] == EOS for t in cutoff["tokens"])
    assert any(s["back_physical_tokens"] < s["front_physical_tokens"] for s in cutoff["steps"])
    assert sum(cutoff["label_agreement_counts"].values()) == sum(sum(s["active_rows"]) for s in cutoff["steps"])
