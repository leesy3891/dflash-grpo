"""oracle-layer-cut, oracle-only and hardcut (ORACLE_HARDCUT.md): CLI, execution shapes, acceptance, workload, MoE.

CPU tests use the tiny fp32 models of test_batch_engine / test_oracle, so a
greedy verify is exact and every token difference is a logic error. CUDA
tests (bf16, the paged/ragged kernels, Gemma-4) are skipped without a GPU:

    CUDA_VISIBLE_DEVICES= python -m pytest test/unit/test_oracle_hardcut.py -q
    CUDA_VISIBLE_DEVICES=<idle GPU UUID> python -m pytest test/unit/test_oracle_hardcut.py -q -k cuda
"""
import csv
import json
import math
from contextlib import contextmanager

import pytest
import torch

from test_batch_engine import EOS, _draft
from test_oracle import (NATURAL_LENGTHS, NATURAL_SEED, PROMPT_LENGTHS, ScriptedDraft, _Snapshots, _assert_bitwise,
                         _cuda_pair, _make_target, _prompts)

from dflash import batch_sweep, fastpath
from dflash.batch import BatchEngine, TargetCache
from dflash.batch_sweep import main
from dflash.oracle import OracleBatchEngine, aggregate_workload, budget_workload, moe_calls, observed_moe_calls
from dflash.verify_split import PACKED_LAYOUT, SplitExecutor, exit_layer

MODELS = ["qwen3-8b", "qwen3.5-9b", "qwen3.5-35b-a3b", "gemma-4-26b-a4b"]
LAYERS = {"qwen3-8b": 36, "qwen3.5-9b": 32, "qwen3.5-35b-a3b": 40, "gemma-4-26b-a4b": 30}


@pytest.fixture(autouse=True)
def default_moe_threshold():
    yield
    fastpath.set_max_dense_pairs(batch_sweep.DEFAULT_MOE_MAX_DENSE_PAIRS)
    fastpath.set_moe_large_kernel("fused")


# --- CLI: plans without models -------------------------------------------------------------------

def _plan(capsys, *extra):
    assert main(["--context-length", "8k", *extra, "--dry-run"]) == 0
    return json.loads(capsys.readouterr().out)


def test_experiment_defaults(capsys):
    plan = _plan(capsys, "--mode", "oracle-layer-cut")
    e = plan["experiment"]
    assert plan["models"] == MODELS and plan["batch_sizes"] == [16] and plan["documents"] == 32
    assert plan["modes"] == ["oracle-layer-cut"] and plan["block_size"] == 16 and plan["max_new_tokens"] == 4096
    assert {c["batch_size"] for c in plan["conditions"]} == {16} and len(plan["conditions"]) == 4
    assert e["groups"] == 2 and e["token_budget"] == 144 and e["layer_cut_n"] == 3
    assert e["accept_policy"] == "verify" and e["measurement_kind"] == "oracle-layer-cut_verify_performance"
    assert e["finished_row_policy"] == "computed_and_frozen" and e["finished_row_width"] == 1
    assert {k: (v["num_layers"], v["exit_layer"]) for k, v in e["layers"].items()} == {
        "qwen3-8b": (36, 12), "qwen3.5-9b": (32, 10), "qwen3.5-35b-a3b": (40, 13), "gemma-4-26b-a4b": (30, 10)}
    assert plan["moe_dispatch"]["max_dense_pairs"] == 256 and plan["moe_dispatch"]["comparator"] == ">="
    assert "oracle" not in plan and "comparison" not in plan
    # Without --verify-graphs every verify is eager and the plan has no key (earlier plans unchanged).
    assert "verify_graphs" not in plan


@pytest.mark.parametrize("mode", ["dflash", "oracle-layer-cut", "oracle-only", "hardcut"])
def test_verify_graphs_plan(capsys, mode):
    """Graphs where the stack has only full-attention and GDN layers, the same section in every mode."""
    plan = _plan(capsys, "--mode", mode, "--batch-size", "16", "--documents", "32", "--verify-graphs", "auto")
    assert plan["verify_graphs"]["setting"] == "auto" and plan["verify_graphs"]["models"] == {
        "qwen3-8b": True, "qwen3.5-9b": True, "qwen3.5-35b-a3b": True, "gemma-4-26b-a4b": False}
    assert not any(_plan(capsys, "--mode", mode, "--batch-size", "16", "--documents", "32",
                         "--verify-graphs", "off")["verify_graphs"]["models"].values())
    on = _plan(capsys, "--mode", mode, "--batch-size", "16", "--documents", "32", "--verify-graphs", "on",
               "--models", "qwen3.5-35b-a3b")
    assert on["verify_graphs"]["models"] == {"qwen3.5-35b-a3b": True}
    assert batch_sweep.verify_graphs_for(on, "qwen3.5-35b-a3b") and not batch_sweep.verify_graphs_for(on, "qwen3-8b")


def test_layer_cut_n_and_modes(capsys):
    e = _plan(capsys, "--mode", "oracle-layer-cut", "--layer-cut-n", "4")["experiment"]
    assert {k: v["exit_layer"] for k, v in e["layers"].items()} == {k: n // 4 for k, n in LAYERS.items()}
    assert e["layers"]["qwen3.5-9b"]["rule"] == "floor(32 / 4)"
    e = _plan(capsys, "--mode", "oracle-only", "--oracle-accept-policy", "force-oracle")["experiment"]
    assert {v["exit_layer"] for v in e["layers"].values()} == {0} and e["execution_layout"] == PACKED_LAYOUT
    assert e["layer_cut_n"] is None and e["accept_policy"] == "force-oracle" and e["finished_row_width"] == 1
    assert e["measurement_kind"] == "oracle-only_force-oracle_performance" and "oracle-assumption" in e["commit_policy"]
    e = _plan(capsys, "--mode", "oracle-only", "--oracle-audit", "--models", "qwen3.5-9b")["experiment"]
    assert e["state_audit"] and e["measurement_kind"].endswith("_audit")


@pytest.mark.parametrize("batch,budget,width", [(16, 144, 9), (32, 128, 4), (8, 128, 16), (72, 144, 2)])
def test_hardcut_width(capsys, batch, budget, width):
    plan = _plan(capsys, "--mode", "hardcut", "--batch-size", str(batch), "--token-budget", str(budget),
                 "--documents", str(batch * 2 if batch > 32 else 32), "--models", "qwen3.5-9b")
    e = plan["experiment"]
    assert e["verify_width"] == e["finished_row_width"] == width and e["verify_inputs_per_step"] == batch * width
    assert e["unused_budget"] == budget - batch * width == 0
    assert e["layers"]["qwen3.5-9b"]["exit_layer"] is None and plan["block_size"] == 16
    assert e["measurement_kind"] == "hardcut_performance" and not e["acquisition_excluded"]


@pytest.mark.parametrize("extra", [
    ["--mode", "hardcut", "--batch-size", "8"],                       # 144 / 8 = 18 > block 16
    ["--mode", "hardcut", "--token-budget", "150"],                   # 150 % 16 != 0
    ["--mode", "hardcut", "--batch-size", "32"],                      # 144 / 32 = 4.5
    ["--mode", "hardcut", "--batch-size", "144", "--documents", "144"],  # 1 input per row
    ["--mode", "hardcut", "--batch-size", "16", "--block-size", "8"],     # 9 > block 8
    ["--modes", "oracle-layer-cut", "oracle-only"],
    ["--modes", "oracle-layer-cut", "dflash"],
    ["--modes", "hardcut", "ar"],
    ["--mode", "oracle-layer-cut", "--batch-sizes", "8", "16"],
    ["--mode", "oracle-layer-cut", "--batch-sizes", "1-32"],
    ["--mode", "oracle-layer-cut", "--documents", "24"],              # 24 % 16
    ["--mode", "oracle-layer-cut", "--batch-size", "5"],              # 32 % 5
    ["--mode", "oracle-only", "--layer-cut-n", "3"],
    ["--mode", "hardcut", "--layer-cut-n", "3"],
    ["--mode", "hardcut", "--oracle-accept-policy", "verify"],
    ["--mode", "hardcut", "--oracle-audit"],
    ["--mode", "oracle-layer-cut", "--layer-cut-n", "1"],
    ["--mode", "oracle-layer-cut", "--layer-cut-n", "41"],
    ["--mode", "oracle-layer-cut", "--oracle-exit-layer", "10"],
    ["--mode", "oracle-layer-cut", "--oracle-source", "teacher"],
    ["--mode", "oracle-only", "--oracle-trace-dir", "x"],
    ["--mode", "oracle-only", "--prefix-diagnostic-steps", "4"],
    ["--mode", "oracle-layer-cut", "--block-size", "1"],
    ["--mode", "oracle-layer-cut", "--gdn-rollback", "snapshot"],
    ["--mode", "oracle-layer-cut", "--oracle-accept-policy", "force"],
    ["--mode", "dflash", "--token-budget", "144"],
    ["--mode", "dflash", "--oracle-accept-policy", "verify"],
    ["--mode", "ar", "--baseline-dir", "x"],
    ["--mode", "hardcut", "--moe-max-dense-pairs", "0"],
    ["--mode", "oracle-only", "--suffix-graphs", "auto"],            # replaced by --verify-graphs
    ["--mode", "hardcut", "--verify-graphs", "on"],                  # Gemma-4: sliding and wide-head layers
    ["--mode", "oracle-only", "--verify-graphs", "always"],
    ["--mode", "ar", "--verify-graphs", "on", "--models", "qwen3.5-35b-a3b"],  # B=16 AR: small expert path
    ["--mode", "dflash-split", "--verify-graphs", "auto"],
    ["--modes", "dcut", "dflash"],
    ["--mode", "dcut", "--dcut", "0"],                                 # D-cut off is --mode dflash
    ["--mode", "dcut", "--dcut", "1.5"],
    ["--mode", "dcut", "--dcut", "-0.25"],
    ["--mode", "dcut", "--dcut", "half"],
    ["--mode", "dflash", "--dcut", "auto"],
    ["--mode", "oracle-only", "--dcut", "0.5"],
    ["--mode", "dcut", "--oracle-accept-policy", "verify"],
    ["--mode", "dcut", "--oracle-audit"],
    ["--mode", "dcut", "--layer-cut-n", "3"],
    ["--mode", "dcut", "--batch-sizes", "8", "16"],
    ["--mode", "dcut", "--block-size", "1"],
    ["--mode", "ar", "--ar-dir", "x"],                                 # the AR run is the reference
    ["--mode", "dflash", "--ar-moe-path", "fused"],                    # an AR-only exception
    ["--mode", "dcut", "--ar-moe-path", "fused"],
    ["--mode", "ar", "--ar-moe-path", "small"],
])
def test_refused_before_any_model_loads(extra):
    with pytest.raises(SystemExit):
        main(["--context-length", "8k", *extra, "--dry-run"])


def test_baseline_plan_keeps_its_shape(capsys):
    """The separate baseline is a plain dflash run at the same B and documents, with the threshold in its plan."""
    plan = _plan(capsys, "--mode", "dflash", "--batch-size", "16", "--documents", "32")
    assert "experiment" not in plan and plan["batch_sizes"] == [16] and plan["documents"] == 32
    assert plan["moe_dispatch"]["max_dense_pairs"] == 256
    assert _plan(capsys, "--mode", "dflash", "--batch-size", "16", "--moe-max-dense-pairs", "512")[
        "moe_dispatch"]["large_path"] == "T * top_k >= 512"
    assert plan["moe_dispatch"]["large_kernel"] == "fused" and "fused_experts" in plan["moe_dispatch"][
        "large_kernel_source"]
    old = _plan(capsys, "--mode", "dflash", "--batch-size", "16", "--moe-large-kernel", "grouped_mm")["moe_dispatch"]
    assert old["large_kernel"] == "grouped_mm" and old != plan["moe_dispatch"]
    assert _plan(capsys)["batch_sizes"] == list(range(1, 33))  # legacy default unchanged


class _Launched(Exception):
    pass


def _resume(tmp_path, monkeypatch, capsys, first, second, resume=True):
    """Write ``first``'s plan into a record directory, then start ``second`` on it (stopped before prompts)."""
    plan = _plan(capsys, *first)
    (tmp_path / "plan.json").write_text(json.dumps(plan))

    def launched(args):
        raise _Launched()
    monkeypatch.setattr(batch_sweep, "prepare_prompts", launched)
    argv = ["--context-length", "8k", *second, "--record-dir", str(tmp_path)] + (["--resume"] if resume else [])
    try:
        main(argv)
    except _Launched:
        return "launched", ""
    except SystemExit:
        return "refused", capsys.readouterr().err
    raise AssertionError("neither refused nor launched")


@pytest.mark.parametrize("second,differs", [
    (["--mode", "oracle-only"], "experiment"),
    (["--mode", "oracle-layer-cut", "--oracle-accept-policy", "force-oracle"], "experiment"),
    (["--mode", "oracle-layer-cut", "--layer-cut-n", "4"], "experiment"),
    (["--mode", "oracle-layer-cut", "--token-budget", "128"], "experiment"),
    (["--mode", "oracle-layer-cut", "--moe-max-dense-pairs", "512"], "moe_dispatch"),
    (["--mode", "oracle-layer-cut", "--batch-size", "8"], "batch_sizes"),
    (["--mode", "oracle-layer-cut", "--models", "qwen3.5-9b"], "models"),
])
def test_resume_needs_the_identical_run(tmp_path, monkeypatch, capsys, second, differs):
    outcome, err = _resume(tmp_path, monkeypatch, capsys, ["--mode", "oracle-layer-cut"], second)
    assert outcome == "refused" and differs in err


def test_resume_allows_only_the_identical_run(tmp_path, monkeypatch, capsys):
    first = ["--mode", "oracle-layer-cut"]
    assert _resume(tmp_path, monkeypatch, capsys, first, first, resume=False)[0] == "refused"  # no overwrite
    assert _resume(tmp_path, monkeypatch, capsys, first, first)[0] == "launched"
    # The baseline pointer feeds the summary only; adding it is not a different run.
    assert _resume(tmp_path, monkeypatch, capsys, first, first + ["--baseline-dir", str(tmp_path)])[0] == "launched"


# --- engine fixtures -----------------------------------------------------------------------------

def _independent(reference):
    """Drafts whose first k tokens do not depend on the block width: row % 3 == 0 always right,
    1 wrong at the first draft only (later drafts right: an accidental match after a reject),
    2 wrong at draft (start % 4)."""
    def script(row, start, count):
        truth = reference[row][start + 1:start + 1 + count]
        truth = truth + [0] * (count - len(truth))
        miss = (None, 0, start % 4)[row % 3]
        return [(t + 1) % EOS if j == miss else t for j, t in enumerate(truth)]
    return script


def _setup(kind="qwen3.5", natural=False, cap=24, lengths=None, script=_independent, seed=None):
    target = _make_target(kind)
    lengths = lengths or (NATURAL_LENGTHS if natural else PROMPT_LENGTHS)
    prompts = _prompts(lengths, seed if seed is not None else (NATURAL_SEED if natural else 3))
    reference = BatchEngine(target, None, eos_ids=[EOS]).run_batch(prompts, cap, 1, natural_eos=natural)["tokens"]
    draft = ScriptedDraft(_draft(False), lengths, script(reference)) if script else _draft(False)
    return target, draft, prompts, reference


def _mlp_tokens(target):
    """Records (layer, input tokens) of every decoder MLP call; returns (calls, remove)."""
    calls = []
    layers = target.model.layers
    hooks = [layer.mlp.register_forward_pre_hook(
        lambda module, args, index=i: calls.append((index, args[0].shape[:-1].numel())))
        for i, layer in enumerate(layers)]
    return calls, lambda: [h.remove() for h in hooks]


def _decode_calls(calls, prompts, layers, teacher=False):
    """Per decode step, the MLP token count of each layer (after the per-row prefills).

    With a teacher every step is two forwards, teacher first: returns (candidate, teacher) lists."""
    decode = calls[len(prompts) * layers:]
    assert len(decode) % layers == 0
    forwards = [[tokens for _, tokens in decode[t:t + layers]] for t in range(0, len(decode), layers)]
    return (forwards[1::2], forwards[0::2]) if teacher else forwards


KINDS = ["qwen3", "qwen3.5", "qwen3.5-moe"]


# --- oracle-layer-cut and oracle-only --------------------------------------------------------------

def test_split_executor_exit_bounds():
    target = _make_target("qwen3.5")
    config = target.config
    with pytest.raises(ValueError):
        SplitExecutor(target, config, 0)  # L_e = 0 is the packed mode only
    with pytest.raises(ValueError):
        SplitExecutor(target, config, 2, pack_from_first_layer=True)
    with pytest.raises(ValueError):
        SplitExecutor(target, config, 4)
    executor = SplitExecutor(target, config, 0, pack_from_first_layer=True)
    assert executor.describe()["execution_layout"] == PACKED_LAYOUT
    assert executor.counts()["attention"]["front"] == 0 and executor.counts()["gdn"]["front"] == 0


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("finished", [None, 1])
def test_oracle_modes_run_the_retained_prefix_only(kind, packed, finished):
    """layer-cut: layers < L_e see B x q, the rest sum(A_i + 1); oracle-only: every layer sees sum(A_i + 1).
    Finished rows: q inputs there by default, ``finished_width`` (the sweep's 1) when given.
    The verify policy commits the candidate's own greedy check: on fp32 the AR output."""
    target, draft, prompts, reference = _setup(kind, cap=30)
    block, layers = 6, target.config.num_hidden_layers
    engine = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=0 if packed else 2,
                               pack_from_first_layer=packed)
    calls, remove = _mlp_tokens(target)
    try:
        result = engine.run_batch(prompts, 30, block, verify="split", teacher="cutoff", budget=12,
                                  finished_width=finished)
    finally:
        remove()
    assert result["tokens"] == reference and result["finished_row_width"] == (finished or block)
    per_step, teacher = _decode_calls(calls, prompts, layers, teacher=True)
    assert len(per_step) == len(teacher) == len(result["steps"])
    assert teacher == [[len(prompts) * block] * layers] * len(result["steps"])  # the teacher is full width
    assert any(not all(s["active_rows"]) for s in result["steps"])
    for s, seen in zip(result["steps"], per_step):
        widths = [a + 1 if live else finished or block for a, live in zip(s["teacher_acceptance"], s["active_rows"])]
        assert s["verify_widths"] == widths
        front = 0 if packed else 2
        assert seen == [len(prompts) * block] * front + [sum(widths)] * (layers - front)
        if packed:
            assert s["packed_input_tokens"] == sum(widths) and s["front_input_tokens"] is None
            assert s["token_layer_work"] == layers * sum(widths) and s["front_layers"] == 0
        else:
            assert s["front_input_tokens"] == len(prompts) * block and s["suffix_input_tokens"] == sum(widths)
            assert s["token_layer_work"] == 2 * len(prompts) * block + (layers - 2) * sum(widths)
    assert any(s["back_physical_tokens"] < len(prompts) * block for s in result["steps"])
    assert result["accept_policy"] == "verify" and result["draft_block_shapes"] == [(len(prompts), block)]


def test_oracle_only_embeds_the_full_block():
    """Only the embedding (and rotary) see [B, q] in oracle-only: layer 0's first operation already sees
    the packed sum(A_i + 1) tokens."""
    target, draft, prompts, reference = _setup("qwen3.5", cap=20)
    block = 6
    engine = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=0, pack_from_first_layer=True)
    embedded, normed = [], []
    hooks = [target.model.embed_tokens.register_forward_hook(
                 lambda module, args, out: embedded.append(tuple(out.shape[:2]))),
             target.model.layers[0].input_layernorm.register_forward_pre_hook(
                 lambda module, args: normed.append(tuple(args[0].shape[:2])))]
    try:
        result = engine.run_batch(prompts, 20, block, verify="split", teacher="cutoff", budget=12)
    finally:
        for hook in hooks:
            hook.remove()
    steps, b = result["steps"], len(prompts)
    decode = normed[b:]  # after the per-row prefills; teacher (full width) then candidate, each step
    assert decode[0::2] == [(b, block)] * len(steps)
    assert decode[1::2] == [(1, sum(s["verify_widths"])) for s in steps]
    assert embedded[b:][1::2] == [(b, block)] * len(steps)
    assert result["tokens"] == reference


@pytest.mark.parametrize("kind", ["qwen3", "qwen3.5"])
@pytest.mark.parametrize("finished", [None, 1])
def test_oracle_modes_keep_the_state_of_full_width(kind, finished):
    """After every step the KV, GDN state (conv window included) and next features equal the full-width
    engine's (fp32 tolerance), finished rows (frozen at any width) included."""
    target, draft, prompts, reference = _setup(kind, cap=30)
    block = 6
    baseline = BatchEngine(target, draft, eos_ids=[EOS])
    baseline.observer = _Snapshots()
    baseline.run_batch(prompts, 30, block)
    expected = baseline.observer.steps
    for exit_at, packed in ((2, False), (0, True)):
        engine = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=exit_at, pack_from_first_layer=packed)
        engine.observer = _Snapshots()
        result = engine.run_batch(prompts, 30, block, verify="split", teacher="cutoff", budget=12,
                                  finished_width=finished)
        assert result["tokens"] == reference and len(engine.observer.steps) == len(expected)
        assert any(not all(s["active_rows"]) for s in result["steps"])
        for t, (mine, theirs) in enumerate(zip(engine.observer.steps, expected)):
            for key in theirs:
                # Packed from layer 0, every fp32 GEMM runs over sum(widths) rows instead of B x q: the
                # rounding differs (observed up to 1.7e-5 on the tapped features, never on the tokens).
                tolerance = 5e-5 if packed and key == "features" else 1e-5
                for a, b in zip(mine[key], theirs[key]):
                    torch.testing.assert_close(a, b, atol=tolerance, rtol=1e-5, msg=f"L_e={exit_at} step {t} {key}")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="causal_conv1d CUDA kernel"))])
def test_packed_conv_matches_the_per_row_conv(device):
    """The packed GDN conv (each row's window then its tokens, rows in one sequence) gives the per-row
    [B, span + q] conv's outputs at every retained token: bitwise on the CUDA kernel, ragged widths and
    width-1 (finished) rows included. Its commit is covered by the state tests above."""
    import inspect

    from transformers.models.qwen3_5 import modeling_qwen3_5

    from dflash.verify_split import Layout, packed_conv
    conv = modeling_qwen3_5.causal_conv1d_fn
    if device == "cpu":
        conv = inspect.unwrap(conv)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    generator = torch.Generator().manual_seed(11)
    widths, q, channels, span = [3, 1, 6, 1, 2, 6, 1, 4], 6, 64, 3
    batch = len(widths)
    layout = Layout(widths, q, [10] * batch)
    weight, bias, window, tokens = (torch.randn(*shape, generator=generator).to(device, dtype) for shape in (
        (channels, span + 1), (channels,), (batch, channels, span), (1, layout.tokens, channels)))
    packed, starts = packed_conv(layout, tokens, window, conv, weight, bias, activation="silu")
    rows = layout.expand(tokens).transpose(1, 2)  # [B, C, q], zeros past each width
    full = conv(torch.cat([window, rows], -1), weight, bias, activation="silu")[:, :, -q:]
    reference = layout.compact(full.transpose(1, 2))
    assert packed.shape == (1, layout.tokens, channels)
    if device == "cuda":
        assert torch.equal(packed, reference)
    else:
        torch.testing.assert_close(packed, reference)
    assert starts.tolist() == [o + span * r for r, o in enumerate(layout.offsets[:-1])]


def _shift_teacher(engine, shift, block):
    original = engine._teacher

    def shifted(block_ids, positions, cache, natural_eos, audit=False):
        taught = original(block_ids, positions, cache, natural_eos, audit)
        taught.matches = [min(max(m + shift, 0), block - 1) for m in taught.matches]
        return taught
    engine._teacher = shifted


@pytest.mark.parametrize("packed", [False, True])
def test_acceptance_cases_exact_teacher(packed):
    """A = 0, A = q - 1 and partial in one batch; an accidental match after a reject does not count;
    verify and force-oracle agree when the teacher is exact."""
    target, draft, prompts, reference = _setup("qwen3.5", cap=30)
    block = 6
    engine = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=0 if packed else 2,
                               pack_from_first_layer=packed)
    verify = engine.run_batch(prompts, 30, block, verify="split", teacher="cutoff", budget=12)
    force = engine.run_batch(prompts, 30, block, verify="split", teacher="cutoff", budget=12, accept="force-oracle")
    assert verify["tokens"] == force["tokens"] == reference
    assert [s["committed"] for s in verify["steps"]] == [s["committed"] for s in force["steps"]]
    labels = [a for s in verify["steps"] for a in s["teacher_acceptance"] if a is not None]
    assert 0 in labels and block - 1 in labels and set(labels) & set(range(1, block - 1))
    # Row 1's first draft is always wrong, the rest right: its label stays 0.
    assert {s["teacher_acceptance"][1] for s in verify["steps"] if s["active_rows"][1]} == {0}
    for s in force["steps"]:
        assert s["forced_extra_drafts"] == [0 if a else None for a in s["active_rows"]]
        assert s["raw_acceptance"] == s["teacher_acceptance"]
        assert s["forced_extra_draft_tokens"] == 0
    assert force["label_agreement_counts"]["equal"] == sum(sum(s["active_rows"]) for s in force["steps"])
    assert force["accept_policy"] == "force-oracle" and verify["accept_policy"] == "verify"


@pytest.mark.parametrize("packed", [False, True])
def test_force_oracle_commits_the_labels(packed):
    """Labels one too long: verify commits its own check (lossless), force-oracle commits the extra draft
    (not lossless) and its correction/bonus comes from the candidate's logits. Labels one too short:
    force-oracle commits less, still on the greedy path."""
    block = 6
    target, draft, prompts, reference = _setup("qwen3.5", cap=30)
    runs = {}
    for shift in (1, -1):
        for accept in ("verify", "force-oracle"):
            engine = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=0 if packed else 2,
                                       pack_from_first_layer=packed)
            _shift_teacher(engine, shift, block)
            runs[shift, accept] = engine.run_batch(prompts, 30, block, verify="split", teacher="cutoff",
                                                   budget=12, accept=accept)
    assert runs[1, "verify"]["tokens"] == reference and runs[-1, "verify"]["tokens"] == reference
    assert runs[-1, "force-oracle"]["tokens"] == reference
    over = runs[1, "force-oracle"]
    assert over["tokens"] != reference
    extra = 0
    for s in over["steps"]:
        for row, live in enumerate(s["active_rows"]):
            if not live:
                continue
            a, candidate = s["teacher_acceptance"][row], s["raw_acceptance"][row]
            assert candidate <= a and s["forced_extra_drafts"][row] == a - candidate
            assert s["accepted"][row] <= a and s["committed"][row] <= a + 1
            assert s["correction_or_bonus"][row] == s["committed"][row] - s["accepted"][row] <= 1
            extra += a - candidate
        assert s["forced_extra_draft_tokens"] == sum(f for f in s["forced_extra_drafts"] if f is not None)
        # The work follows the label, not the candidate's (earlier) reject.
        assert s["suffix_input_tokens" if not packed else "packed_input_tokens"] == sum(s["verify_widths"])
    assert extra > 0 and over["workload_totals"]["forced_extra_draft_tokens_sum"] == extra
    for s in runs[-1, "force-oracle"]["steps"]:
        assert all(f in (0, None) for f in s["forced_extra_drafts"])
        assert all(c <= a + 1 for c, a, live in zip(s["committed"], s["teacher_acceptance"], s["active_rows"]) if live)


@pytest.mark.parametrize("finished", [None, 1])
def test_force_oracle_eos_cap_and_frozen_rows(finished):
    """EOS and the cap still clip a forced commit; finished rows commit nothing and keep their width
    (q, or ``finished_width``), in the suffix only: the front still sees them whole."""
    block, cap = 6, 14
    target, draft, prompts, _ = _setup("qwen3.5", natural=True, cap=cap)
    engine = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=2)
    _shift_teacher(engine, 2, block)
    result = engine.run_batch(prompts, cap, block, natural_eos=True, verify="split", teacher="cutoff", budget=40,
                              accept="force-oracle", finished_width=finished)
    width = finished or block
    for tokens in result["tokens"]:
        assert len(tokens) <= cap and EOS not in tokens[:-1]
    steps = result["steps"]
    assert any(not all(s["active_rows"]) and any(s["active_rows"]) for s in steps)
    previous = None
    for s in steps:
        for row, live in enumerate(s["active_rows"]):
            if not live:
                assert s["committed"][row] == s["accepted"][row] == 0 and s["verify_widths"][row] == width
                assert s["forced_extra_drafts"][row] is None
                if previous:
                    assert s["output_lengths"][row] == previous["output_lengths"][row]
        assert s["finished_row_input_tokens"] == width * (len(prompts) - sum(s["active_rows"]))
        assert s["front_finished_row_input_tokens"] == block * (len(prompts) - sum(s["active_rows"]))
        previous = s


def test_budget_workload_at_b16():
    """B = 16, block 16, budget 144: rooms differ by exactly 16 while all rows are active, are signed,
    and the run figures pool every step."""
    def mostly_right(reference):
        def script(row, start, count):
            truth = reference[row][start + 1:start + 1 + count]
            truth = truth + [0] * (count - len(truth))
            return [(truth[0] + 1) % EOS] + truth[1:] if row % 4 == 1 else truth
        return script
    lengths = tuple(range(9, 25))
    target, draft, prompts, reference = _setup("qwen3.5", cap=40, lengths=lengths, seed=4, script=mostly_right)
    layers = target.config.num_hidden_layers
    engine = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=1)
    result = engine.run_batch(prompts, 40, 16, verify="split", teacher="cutoff", budget=144)
    assert result["tokens"] == reference
    steps = result["steps"]
    for s in steps:
        live = sum(s["active_rows"])
        drafts = sum(a for a in s["teacher_acceptance"] if a is not None)
        assert s["oracle_accepted_draft_tokens"] == drafts
        assert s["oracle_retained_active_input_tokens"] == drafts + live
        assert s["room_from_accepted_drafts"] == 144 - drafts
        assert s["room_from_active_inputs"] == 144 - drafts - live
        assert s["room_from_accepted_drafts"] - s["room_from_active_inputs"] == live
        if live == 16:
            assert s["room_from_accepted_drafts"] - s["room_from_active_inputs"] == 16
        assert s["front_input_tokens"] == 256 and s["room_front_physical_inputs"] == 144 - 256
        assert s["suffix_input_tokens"] == sum(s["verify_widths"])
        assert s["room_suffix_physical_inputs"] == 144 - s["suffix_input_tokens"]
        assert s["front_finished_row_input_tokens"] == 16 * (16 - live)
        assert s["token_layer_work"] == 256 + (layers - 1) * s["suffix_input_tokens"]
        assert s["full_width_token_layer_work"] == s["teacher_token_layer_work"] == layers * 256
        assert s["committed_output_tokens"] == sum(s["committed"])
        assert s["candidate_accepted_draft_tokens"] == sum(a for a in s["raw_acceptance"] if a is not None)
    assert any(s["room_from_accepted_drafts"] < 0 for s in steps)  # signed, not clamped
    totals = result["workload_totals"]
    assert totals["workload_steps"] == len(steps)
    assert totals["token_layer_work_sum"] == sum(s["token_layer_work"] for s in steps)
    assert totals["room_from_active_inputs_min"] == min(s["room_from_active_inputs"] for s in steps)
    assert totals["room_from_accepted_drafts_steps_over_budget"] == sum(s["room_from_accepted_drafts"] < 0 for s in steps)
    assert totals["room_front_physical_inputs_steps_over_budget"] == len(steps)
    assert totals["hardcut_input_tokens_sum"] is None and totals["packed_input_tokens_mean"] is None


def test_budget_workload_formulas():
    common = dict(budget=144, num_layers=10, batch=4, draft_width=16, active=[True, True, True, False],
                  candidate=[3, 0, 15, 2], accepted=[3, 0, 15, 0], committed=[4, 1, 16, 0], forced=None, teacher=True)
    cut = budget_workload(exit_layer=3, widths=[4, 1, 16, 16], oracle=[3, 0, 15, 9], **common)
    assert (cut["oracle_accepted_draft_tokens"], cut["oracle_retained_active_input_tokens"]) == (18, 21)
    assert (cut["room_from_accepted_drafts"], cut["room_from_active_inputs"]) == (126, 123)
    assert (cut["front_input_tokens"], cut["suffix_input_tokens"], cut["finished_row_input_tokens"]) == (64, 37, 16)
    assert cut["token_layer_work"] == 3 * 64 + 7 * 37 and cut["teacher_token_layer_work"] == 640
    assert cut["room_front_physical_inputs"] == 80 and cut["room_suffix_physical_inputs"] == 107
    packed = budget_workload(exit_layer=0, widths=[4, 1, 16, 16], oracle=[3, 0, 15, 9], **common)
    assert packed["packed_input_tokens"] == 37 and packed["token_layer_work"] == 370
    assert packed["room_from_physical_inputs"] == 107 and packed["front_input_tokens"] is None
    hard = budget_workload(exit_layer=None, widths=[9] * 4, oracle=None, **dict(common, teacher=False))
    assert hard["hardcut_input_tokens"] == 36 and hard["token_layer_work"] == 360
    assert hard["room_from_accepted_drafts"] is None and hard["teacher_token_layer_work"] == 0
    over = budget_workload(exit_layer=0, widths=[16] * 4, oracle=[15] * 4, **dict(common, budget=8))
    assert over["room_from_physical_inputs"] == 8 - 64 and over["room_from_accepted_drafts"] == 8 - 45
    totals = aggregate_workload([hard, dict(hard, token_layer_work=100)])
    assert totals["token_layer_work_sum"] == 460 and totals["token_layer_work_min"] == 100
    assert totals["room_from_physical_inputs_steps_over_budget"] == 0


# --- hardcut ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
def test_hardcut_shapes_and_lossless(kind):
    """The drafter proposes [B, 16]; every target layer verifies B x w each step, finished rows and the
    last step included; the output is the greedy (AR) output."""
    block, width, cap = 16, 4, 14
    target, draft, prompts, reference = _setup(kind, natural=True, cap=cap)
    layers = target.config.num_hidden_layers
    engine = OracleBatchEngine(target, draft, eos_ids=[EOS])
    calls, remove = _mlp_tokens(target)
    try:
        result = engine.run_batch(prompts, cap, block, natural_eos=True, verify_width=width,
                                  budget=len(prompts) * width)
    finally:
        remove()
    assert result["tokens"] == reference
    assert result["draft_block_shapes"] == [(len(prompts), block)] and result["verify_width"] == width
    per_step = _decode_calls(calls, prompts, layers)
    assert per_step == [[len(prompts) * width] * layers] * len(result["steps"])
    steps = result["steps"]
    assert any(not all(s["active_rows"]) for s in steps)
    for s in steps:
        assert s["actual_verify_tokens"] == s["hardcut_input_tokens"] == len(prompts) * width
        assert s["verify_widths"] == [width] * len(prompts) and s["draft_width"] == block
        assert s["room_from_physical_inputs"] == 0 and s["token_layer_work"] == layers * len(prompts) * width
        assert s["finished_row_input_tokens"] == width * (len(prompts) - sum(s["active_rows"]))
        assert all(k <= width for k in s["kept"]) and s["oracle_accepted_draft_tokens"] is None
    assert result["accept_policy"] is None and "oracle_teacher_excluded_s" not in result


@pytest.mark.parametrize("kind", ["qwen3", "qwen3.5"])
def test_hardcut_equals_a_block_w_engine_on_the_same_drafts(kind):
    """With drafts that do not depend on the block width, a 16-wide draft verified on its first w inputs
    is the baseline engine at block w: tokens, commits and the state after every step."""
    width = 4
    target, draft, prompts, reference = _setup(kind, cap=30)
    baseline = BatchEngine(target, draft, eos_ids=[EOS])
    baseline.observer = _Snapshots()
    expected = baseline.run_batch(prompts, 30, width)
    engine = OracleBatchEngine(target, draft, eos_ids=[EOS])
    engine.observer = _Snapshots()
    result = engine.run_batch(prompts, 30, 16, verify_width=width, budget=len(prompts) * width)
    assert result["tokens"] == expected["tokens"] == reference
    assert result["kept"] == expected["kept"]
    _assert_bitwise(engine.observer.steps, baseline.observer.steps, "hardcut")


def test_hardcut_refuses_other_widths_and_paths():
    target, draft, prompts, _ = _setup("qwen3.5", cap=8)
    engine = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=2)
    for options in (dict(verify_width=1), dict(verify_width=17), dict(verify_width=4, verify="split"),
                    dict(verify_width=4, verify="split", teacher="cutoff"), dict(budget=0), dict(budget=True),
                    dict(verify="split", teacher="cutoff", accept="force"), dict(accept="force-oracle"),
                    dict(verify="split", accept="force-oracle"), dict(audit=True),
                    dict(finished_width=1), dict(verify="split", finished_width=1),
                    dict(verify="split", teacher="control", finished_width=1),
                    dict(verify="split", teacher="cutoff", finished_width=0),
                    dict(verify="split", teacher="cutoff", finished_width=17),
                    dict(verify="split", teacher="cutoff", finished_width=True)):
        with pytest.raises(ValueError):
            engine.run_batch(prompts, 8, 16, **options)


# --- teacher timing and audit ----------------------------------------------------------------------

def test_teacher_costs_are_split_and_excluded():
    target, draft, prompts, reference = _setup("qwen3.5", cap=20)
    engine = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=2)
    plain = engine.run_batch(prompts, 20, 6, verify="split", teacher="cutoff", budget=12)
    audited = engine.run_batch(prompts, 20, 6, verify="split", teacher="cutoff", budget=12, audit=True)
    assert plain["tokens"] == audited["tokens"] == reference
    assert plain["oracle_audit_s"] == 0 and audited["oracle_audit_s"] > 0 and audited["state_audit"]
    for result in (plain, audited):
        steps = result["steps"]
        parts = result["oracle_teacher_forward_s"] + result["oracle_restore_s"] + result["oracle_audit_s"]
        assert result["oracle_teacher_excluded_s"] == pytest.approx(parts)
        assert result["wall_decode_s"] - result["decode_s"] == pytest.approx(parts)
        assert all(s["oracle_teacher_forward_s"] > 0 and s["oracle_restore_s"] >= 0 for s in steps)


@pytest.mark.parametrize("kind", ["qwen3", "qwen3.5"])
def test_audit_detects_a_changed_state(kind, monkeypatch):
    """A teacher that left the cache changed (simulated after its forward) is an error, not a record."""
    target, draft, prompts, _ = _setup(kind, cap=12)
    engine = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=2)
    caches = []
    prepare = TargetCache.prepare

    def recording(self, *args, **kwargs):
        caches.append(self)
        return prepare(self, *args, **kwargs)
    monkeypatch.setattr(TargetCache, "prepare", recording)
    phase = engine.phase

    @contextmanager
    def corrupting(name, **kwargs):
        with phase(name, **kwargs):
            yield
        if name == "oracle_teacher":
            cache = caches[-1]
            gdn = [layer for layer in cache.layers if getattr(layer, "recurrent_states", None)]
            if gdn:
                gdn[0].recurrent_states[0].add_(1.0)
            else:
                next(iter(cache.buffers.values()))[0][0, :, 0].add_(1.0)
    engine.phase = corrupting
    assert engine.run_batch(prompts, 12, 5, verify="split", teacher="cutoff")["tokens"]  # unaudited: not seen
    with pytest.raises(RuntimeError, match="left the cache changed"):
        engine.run_batch(prompts, 12, 5, verify="split", teacher="cutoff", audit=True)


# --- MoE dispatch ------------------------------------------------------------------------------------

@pytest.mark.parametrize("top_k", [2, 4, 6, 8])
def test_moe_threshold_boundary(top_k):
    edge = math.ceil(256 / top_k)  # the first T with T * top_k >= 256
    assert fastpath.moe_path(edge - 1, top_k) == "small"
    assert fastpath.moe_path(edge, top_k) == "fused"
    assert fastpath.moe_path(edge, top_k, large="grouped_mm") == "grouped_mm"
    for threshold in (192, 512):
        edge = math.ceil(threshold / top_k)
        assert fastpath.moe_path(edge - 1, top_k, threshold) == "small"
        assert fastpath.moe_path(edge, top_k, threshold) == "fused"


def test_moe_top8_31_32_33():
    """248 / 256 / 264 pairs; >= at 256. At 512 the comparator is still >=: 64 tokens go to the large path."""
    assert [fastpath.moe_path(t, 8) for t in (31, 32, 33)] == ["small", "fused", "fused"]
    assert fastpath.moe_path(64, 8, 512) == "fused" and fastpath.moe_path(63, 8, 512) == "small"
    policy = fastpath.moe_dispatch_policy()
    assert policy["max_dense_pairs"] == 256 and policy["comparator"] == ">=" and policy["large_kernel"] == "fused"
    with pytest.raises(ValueError):
        fastpath.set_max_dense_pairs(0)
    fastpath.set_moe_large_kernel("grouped_mm")
    assert fastpath.moe_path(32, 8) == "grouped_mm" and fastpath.moe_dispatch_policy()["large_kernel"] == "grouped_mm"
    with pytest.raises(ValueError):
        fastpath.set_moe_large_kernel("triton")


def _experts(num_experts):
    from transformers.models.qwen3_5_moe import configuration_qwen3_5_moe, modeling_qwen3_5_moe
    torch.manual_seed(0)
    config = configuration_qwen3_5_moe.Qwen3_5MoeTextConfig(hidden_size=32, moe_intermediate_size=16,
                                                            num_experts=num_experts, num_experts_per_tok=8)
    experts = modeling_qwen3_5_moe.Qwen3_5MoeExperts(config).float()
    for parameter in experts.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    return experts


@pytest.mark.parametrize("large", ["fused", "grouped_mm"])
@pytest.mark.parametrize("threshold", [256, 192, 512])
def test_experts_forward_dispatch(threshold, large):
    """The installed expert forward takes the path moe_path names, at each call's own T (top-k from the call).
    On CPU the fused path runs transformers' grouped_mm as its reference (counted apart, reported as fused)."""
    experts = _experts(16)
    fastpath.set_max_dense_pairs(threshold)
    fastpath.set_moe_large_kernel(large)
    for tokens in (31, 32, 33):
        hidden = torch.randn(tokens, 32)
        index = torch.stack([torch.randperm(16)[:8] for _ in range(tokens)])
        weights = torch.rand(tokens, 8)
        fastpath.counters.clear()
        out = fastpath.small_batch_experts_forward(experts, hidden, index, weights)
        observed = observed_moe_calls(fastpath.counters)
        path = fastpath.moe_path(tokens, index.shape[1])
        assert observed[path] == 1 and sum(observed.values()) == 1
        assert path == (large if tokens * 8 >= threshold else "small")
        if path == "fused":
            assert fastpath.counters == {"experts:fused_cpu_reference": 1}
        fastpath.set_max_dense_pairs(10 ** 6)
        small = fastpath.small_batch_experts_forward(experts, hidden, index, weights)
        fastpath.set_max_dense_pairs(1)
        grouped = fastpath.small_batch_experts_forward(experts, hidden, index, weights)
        fastpath.set_max_dense_pairs(threshold)
        torch.testing.assert_close(small, grouped, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out, small if path == "small" else grouped)


def test_fused_kernel_refuses_unknown_gates():
    """Loading with the fused large path refuses expert modules it has no form of; grouped_mm takes them."""
    from transformers.activations import GELUActivation
    experts = _experts(16)
    assert fastpath.fused_activation(experts) == "SILU"
    experts.act_fn = GELUActivation()  # exact GELU: no vLLM gated form
    assert fastpath.fused_activation(experts) is None
    holder = torch.nn.Module()
    holder.experts = experts
    experts.config._experts_implementation_internal = "grouped_mm"
    with pytest.raises(NotImplementedError, match="fused MoE"):
        fastpath.install(holder, attention=False)
    fastpath.set_moe_large_kernel("grouped_mm")
    assert fastpath.install(holder, attention=False)["experts_large_kernel"] == "grouped_mm"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="vLLM's Triton fused MoE")
@pytest.mark.parametrize("act", ["silu", "gelu_pytorch_tanh"])
def test_cuda_fused_experts_match_grouped_mm(act):
    """bf16: the fused kernel against transformers' grouped_mm at the 35B/Gemma top-8 boundary and a prefill,
    on a non-current device when there are two (Triton launches on the current one)."""
    from transformers.activations import ACT2FN
    experts = _experts(64)
    experts.act_fn = ACT2FN[act]
    devices = [torch.device("cuda", i) for i in range(min(2, torch.cuda.device_count()))]
    for device in devices:
        module = experts.to(device, torch.bfloat16)
        for tokens in (32, 144, 256, 2048):
            generator = torch.Generator().manual_seed(tokens)
            hidden = torch.randn(tokens, 32, generator=generator).to(device, torch.bfloat16)
            weights, index = torch.randn(tokens, 64, generator=generator).softmax(-1).topk(8, -1)
            weights, index = weights.to(device), index.to(device)
            fastpath.counters.clear()
            with torch.cuda.device(devices[0]):
                fused = fastpath.small_batch_experts_forward(module, hidden, index, weights)
            assert fastpath.counters == {"experts:fused": 1}
            fastpath.set_moe_large_kernel("grouped_mm")
            grouped = fastpath.small_batch_experts_forward(module, hidden, index, weights)
            fastpath.set_moe_large_kernel("fused")
            assert fused.dtype == grouped.dtype and fused.device == device
            scale = grouped.float().abs().max()
            assert (fused.float() - grouped.float()).abs().max() <= 2e-2 * scale, (act, device, tokens)


def test_check_moe_dispatch():
    layout = (4, 8)
    counters = {"experts:fused": 2 * 4 + 4, "experts:triton": 4}
    decode = [moe_calls([(16, 4)], 8), moe_calls([(32, 4)], 8)]
    found = batch_sweep.check_moe_dispatch(layout, [8000, 9000], decode[1:] + decode[:1], counters, "t")
    assert found["expected"] == {"small": 4, "fused": 12, "grouped_mm": 0, "fallback": 0}
    with pytest.raises(RuntimeError, match="MoE dispatch"):  # the other large-path kernel served the calls
        batch_sweep.check_moe_dispatch(layout, [8000, 9000], decode, {"experts:grouped_mm": 12, "experts:triton": 4},
                                       "t")
    assert batch_sweep.check_moe_dispatch((0, None), [8000], [], {}, "dense") is None
    with pytest.raises(RuntimeError, match="MoE dispatch"):
        batch_sweep.check_moe_dispatch(layout, [8000, 9000], decode, dict(counters, **{"experts:triton": 3}), "t")
    with pytest.raises(RuntimeError, match="MoE dispatch"):
        batch_sweep.check_moe_dispatch(layout, [8000, 9000], decode,
                                       dict(counters, **{"experts:grouped_mm_fallback": 1}), "t")


@pytest.mark.parametrize("mode", ["oracle-layer-cut", "oracle-only", "hardcut"])
def test_engine_moe_calls_match_the_rule(mode):
    """Candidate and teacher expert calls, counted apart, equal the per-step expectation plus the prefills."""
    target, draft, prompts, reference = _setup("qwen3.5-moe", cap=20)
    fastpath.install(target)
    fastpath.set_max_dense_pairs(30)  # top-2: prefills (>= 15 tokens) grouped, small decode parts small
    engine = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer={"oracle-layer-cut": 2, "oracle-only": 0}.get(mode),
                               pack_from_first_layer=mode == "oracle-only")
    fastpath.counters.clear()
    if mode == "hardcut":
        result = engine.run_batch(prompts, 20, 16, verify_width=4, budget=12)  # 12 tokens x top-2 < 30
    else:
        result = engine.run_batch(prompts, 20, 6, verify="split", teacher="cutoff", budget=12)
    assert result["tokens"] == reference
    layout = (engine.moe_layers, engine.top_k)
    assert layout == (4, 2)
    found = batch_sweep.check_moe_dispatch(layout, [len(p) for p in prompts],
                                           [s["moe_expected_calls"] for s in result["steps"]], fastpath.counters, "c")
    assert found["observed"]["small"] and found["observed"]["fused"]
    if mode != "hardcut":
        teacher = batch_sweep.check_moe_dispatch(layout, [], [s["teacher_moe_expected_calls"] for s in result["steps"]],
                                                 result["teacher_fastpath_counters"], "teacher")
        assert teacher["expected"]["fused"] == 4 * len(result["steps"])  # 3 x 6 tokens x top-2 >= 30


# --- the static suffix path (padded counts; CUDA graphs on a GPU) ----------------------------------

def _static_store():
    from dflash.verify_split import FieldStore
    stores = {}
    return lambda device, sizes: stores.setdefault(str(device), FieldStore(device, sizes))


def test_static_layout_fields():
    """Padding follows the last row: it ends the last row's causal query sequence with its K/V right after
    that row's tokens (no sequence of its own: a flash grid row), conv positions after the last row's tokens,
    the [B, q] scatter's extra row, slot 0 for gathers, token 0's experts. Two layouts of one padded count read
    the same addresses; the query bound covers every layout of the count."""
    from dflash.verify_split import StaticLayout
    store = _static_store()
    layout = StaticLayout([3, 1, 2], 4, [10, 20, 30], physical=8, max_physical=16, max_pads=5, page=64,
                          span=3, stores=store)
    f = layout.on("cpu")
    assert (layout.tokens, layout.physical, layout.max_query) == (6, 8, 6)
    assert f.flat.tolist() == [0, 1, 2, 4, 8, 9, 12, 12] and f.gather.tolist() == [0, 1, 2, 4, 8, 9, 0, 0]
    assert f.rows.tolist() == [0, 0, 0, 1, 2, 2, 2, 2] and f.pos_full.tolist() == [10, 11, 12, 20, 30, 31, 32, 33]
    assert f.route.tolist() == [0, 1, 2, 3, 4, 5, 0, 0]
    assert f.cu.tolist() == [0, 3, 4, 8] and f.used.tolist() == [13, 21, 34]
    assert f.cu_k.tolist() == [0, 64, 128, 192] and f.pages.tolist() == [[0], [1], [2]]
    # conv sequence: [w w w t t t][w w w t][w w w t t][pad pad]
    assert f.token_at.tolist() == [3, 4, 5, 9, 13, 14, 15, 16] and f.starts.tolist() == [0, 6, 10]
    assert f.window_at.tolist() == [0, 1, 2, 6, 7, 8, 10, 11, 12]
    packed = torch.arange(1.0, 17.0).view(1, 8, 2)
    rows = layout.expand(packed)
    assert rows.shape == (3, 4, 2) and torch.equal(layout.compact(rows), packed[:, :6])
    assert rows[1, 1:].abs().sum() == 0 and rows[2, 2:].abs().sum() == 0
    other = StaticLayout([1, 4, 2], 4, [5, 6, 7], physical=8, max_physical=16, max_pads=5, page=64, span=3,
                         stores=store)
    g = other.on("cpu")
    assert g.flat.data_ptr() == f.flat.data_ptr() and g.used.data_ptr() == f.used.data_ptr()
    assert g.flat.tolist() == [0, 4, 5, 6, 7, 8, 9, 12] and g.used.tolist() == [6, 10, 10]
    # Shapes follow the padded count only: a graph captured without padding replays steps with it.
    full = StaticLayout([2, 4, 2], 4, [5, 6, 7], physical=8, max_physical=16, max_pads=5, page=64, span=3,
                        stores=store)
    assert full.tokens == full.physical == 8 and full.max_query == layout.max_query
    assert full.expand(packed).untyped_storage().nbytes() == rows.untyped_storage().nbytes() == 13 * 2 * 4
    # More padding than the count allows, or no room after the last row: refused.
    with pytest.raises(ValueError, match="padding tokens"):
        StaticLayout([1, 1, 1], 4, [5, 6, 7], physical=8, max_physical=16, max_pads=4, page=64, span=3, stores=store)
    with pytest.raises(RuntimeError, match="no room"):
        StaticLayout([3, 1, 2], 4, [10, 20, 61], physical=8, max_physical=16, max_pads=5, page=64, span=3,
                     stores=store)


def test_static_padding_bounds():
    """max_pads bounds physical - T over every T with this physical count; max_query bounds every sequence."""
    from types import SimpleNamespace
    from dflash.verify_split import SuffixRunner
    for moe, batch, width in ((False, 16, 16), (True, 16, 16), (True, 4, 16), (False, 3, 4), (True, 40, 16)):
        executor = SimpleNamespace(suffix=[], gdn=[], moe=[0] if moe else [], top_k=8 if moe else None, config=None)
        runner = SuffixRunner(executor)
        for tokens in range(batch, batch * width + 1):
            physical = runner.physical(tokens)
            assert 0 <= physical - tokens <= runner.max_pads(physical, batch) < runner.room()
            last = min(width, tokens - (batch - 1))  # the longest last row this T allows
            bound = max(width, min(width + runner.max_pads(physical, batch), physical - batch + 1))
            assert last + physical - tokens <= bound


@pytest.fixture
def torch_gdn(monkeypatch):
    """conftest's CPU GDN functions, also when CUDA is visible (CPU models, CUDA-only extensions)."""
    import inspect
    from transformers.models.qwen3_5 import modeling_qwen3_5
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe
    for module in (modeling_qwen3_5, modeling_qwen3_5_moe):
        for name in ("causal_conv1d_fn", "causal_conv1d_update",
                     "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
            monkeypatch.setattr(module, name, inspect.unwrap(getattr(module, name)))


@pytest.mark.usefixtures("torch_gdn")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("packed", [False, True])
def test_static_path_pads_and_keeps_the_output(kind, packed):
    """verify_graphs on CPU runs the static path eagerly. Every suffix layer sees the padded count (a multiple
    of 8; MoE: at least the first count off the small expert path), the output stays the greedy one, and after
    every step the KV, GDN state and next features are the unpadded split's (fp32 tolerance: other GEMM rows)."""
    target, draft, prompts, reference = _setup(kind, cap=30)
    if kind == "qwen3.5-moe":
        fastpath.install(target)
        fastpath.set_max_dense_pairs(30)  # top-2: from 16 tokens on the large path
    block, layers = 6, target.config.num_hidden_layers
    front = 0 if packed else 2
    runs = {}
    for graphs in (False, True):
        engine = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=front, pack_from_first_layer=packed,
                                   verify_graphs=graphs)
        engine.observer = _Snapshots()
        calls, remove = _mlp_tokens(target)
        try:
            result = engine.run_batch(prompts, 30, block, verify="split", teacher="cutoff", budget=12,
                                      finished_width=1)
        finally:
            remove()
        runs[graphs] = engine, result, calls
    engine, static, calls = runs[True]
    assert static["tokens"] == runs[False][1]["tokens"] == reference
    minimum = engine.executor.runner.minimum()
    assert minimum == (16 if kind == "qwen3.5-moe" else 8)
    per_step, _ = _decode_calls(calls, prompts, layers, teacher=True)
    for s, seen in zip(static["steps"], per_step):
        tokens = sum(s["verify_widths"])
        physical = max(minimum, -(-tokens // 8) * 8)
        assert s["back_physical_tokens"] == physical and s["suffix_padding_tokens"] == physical - tokens
        assert seen == [len(prompts) * block] * front + [physical] * (layers - front)
        assert s["suffix_graph"] == "eager" and s["suffix_graph_capture_s"] == 0
    assert any(s["suffix_padding_tokens"] for s in static["steps"])
    assert static["suffix_execution"]["steps"] == dict(replay=0, captured=0, eager=len(static["steps"]))
    if front:  # the front's [B, q] runner: no CUDA, eager
        assert static["verify_execution"]["steps"] == dict(replay=0, captured=0, eager=len(static["steps"]))
    else:
        assert "verify_execution" not in static
    for t, (mine, theirs) in enumerate(zip(engine.observer.steps, runs[False][0].observer.steps)):
        for key in theirs:
            for a, b in zip(mine[key], theirs[key]):
                torch.testing.assert_close(a, b, atol=5e-5, rtol=1e-5, msg=f"step {t} {key}")


def test_static_path_refuses_sliding_and_wide_layers():
    from test_oracle import _gemma
    target = _gemma("cpu")
    with pytest.raises(NotImplementedError, match="graph path"):
        SplitExecutor(target, target.config, 0, pack_from_first_layer=True, graphs=True)


def _cuda_graph_pair(kind, devices=1):
    """devices=2: layers 0..L-2 and the embeddings on cuda:0, the last layer, norm and head on cuda:1, by an
    accelerate device map as the loader places a real target; either suffix then spans both devices."""
    if kind != "qwen3.5-moe" and devices == 1:
        return _cuda_pair(kind)
    from accelerate import dispatch_model
    from test_oracle import _make_target
    _, draft = _cuda_pair("qwen3.5")
    target = _make_target(kind).to(torch.bfloat16)
    if devices == 1:
        target = target.to("cuda")
    else:
        last = target.config.num_hidden_layers - 1
        device_map = {f"model.layers.{i}": int(i == last) for i in range(last + 1)}
        target = dispatch_model(target, dict(device_map, **{"model.embed_tokens": 0, "model.rotary_emb": 0,
                                                            "model.norm": 1, "lm_head": 1}))
    fastpath.install(target)
    return target, draft


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("mode", ["oracle-layer-cut", "oracle-only"])
@pytest.mark.parametrize("devices", [1, 2])
def test_cuda_split_graphs_replay_the_static_path(kind, mode, devices):
    """bf16: with graphs every candidate step captures-and-replays or replays, and the run is bitwise the
    same static path run eagerly (tokens, KV, GDN state, features after every step). Captures stay out of
    decode_s; the coverage counters count the replays. On two devices the suffix is two segments, the
    second's input the first's output. oracle-layer-cut: the front [B, q] layers by their own graph,
    captured at the first step. MoE: threshold 32 (top-2), so the front's 24 tokens take the fused path."""
    if torch.cuda.device_count() < devices:
        pytest.skip("needs a second GPU")
    target, draft = _cuda_graph_pair(kind, devices)
    prompts = _cuda_prompts()
    block, cap = 6, 40
    packed = mode == "oracle-only"
    if kind == "qwen3.5-moe":
        fastpath.set_max_dense_pairs(32)
    runs = {}
    for graphs in (False, True):
        engine = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=0 if packed else 2,
                                   pack_from_first_layer=packed, verify_graphs=True)
        engine.executor.runner.graphs = graphs
        if engine.front is not None:
            engine.front.graphs = graphs
        engine.observer = _Snapshots()
        fastpath.counters.clear()
        result = engine.run_batch(prompts, cap, block, verify="split", teacher="cutoff", budget=12)
        batch_sweep.check_split_coverage(engine, result, fastpath.counters, draft, [len(p) for p in prompts])
        batch_sweep.check_teacher_coverage(engine, result)
        if engine.moe_layers:
            batch_sweep.check_moe_dispatch((engine.moe_layers, engine.top_k), [len(p) for p in prompts],
                                           [s["moe_expected_calls"] for s in result["steps"]], fastpath.counters, kind)
        runs[graphs] = engine, result
    (eager, plain), (engine, graphed) = runs[False], runs[True]
    assert len(engine.executor.runner.segments) == devices
    assert graphed["tokens"] == plain["tokens"] and graphed["kept"] == plain["kept"]
    _assert_bitwise(engine.observer.steps, eager.observer.steps, f"{kind} {mode} graphs")
    kinds = graphed["suffix_execution"]["steps"]
    buckets = {s["back_physical_tokens"] for s in graphed["steps"]}
    assert kinds == dict(replay=len(graphed["steps"]) - len(buckets), captured=len(buckets), eager=0)
    assert graphed["suffix_execution"]["capture_failures"] == {}
    assert graphed["suffix_execution"]["capture_s"] > 0 and plain["suffix_execution"]["capture_s"] == 0
    if packed:
        assert engine.front is None and "verify_execution" not in graphed
    else:
        steps = len(graphed["steps"])
        assert graphed["verify_execution"]["steps"] == dict(replay=steps - 1, captured=1, eager=0)
        assert plain["verify_execution"]["steps"] == dict(replay=0, captured=0, eager=steps)
        assert graphed["verify_execution"]["part"] == "front" and graphed["verify_execution"]["layers"] == [0, 1]
        assert graphed["verify_execution"]["capture_failures"] == {}
    assert graphed["decode_s"] < graphed["wall_decode_s"]


def _target_coverage(engine, result, counters):
    """The sweep's dflash/hardcut checks: one flash call per attention layer and step, one GDN kernel per
    GDN layer and step."""
    steps = len(result["steps"])
    types = engine.config.layer_types
    assert counters.get("attention:flash_paged_target", 0) == steps * sum(k != "linear_attention" for k in types)
    if engine.gdn_rollback:
        assert counters.get("gdn:batch_recurrent", 0) == steps * sum(k == "linear_attention" for k in types)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("mode", ["dflash", "hardcut"])
@pytest.mark.parametrize("devices", [1, 2])
def test_cuda_rect_graphs_replay_the_eager_verify(kind, mode, devices):
    """bf16: the rectangular verify by graphs (the baseline engine; the hardcut) is bitwise the eager one:
    tokens, KV, GDN state and features after every step, and the same kernel counters. The first step
    captures, every later one replays; captures stay out of decode_s. On two devices two segments. MoE:
    threshold 8 (top-2), so the [B, w] expert calls take the fused path (the small one cannot be captured)."""
    if torch.cuda.device_count() < devices:
        pytest.skip("needs a second GPU")
    target, draft = _cuda_graph_pair(kind, devices)
    prompts = _cuda_prompts()
    cap, width = 40, 4
    if kind == "qwen3.5-moe":
        fastpath.set_max_dense_pairs(8)
    runs = {}
    for graphs in (False, True):
        fastpath.counters.clear()
        if mode == "dflash":
            engine = BatchEngine(target, draft, eos_ids=[EOS], verify_graphs=graphs)
            engine.observer = _Snapshots()
            result = engine.run_batch(prompts, cap, 6)
        else:
            engine = OracleBatchEngine(target, draft, eos_ids=[EOS], verify_graphs=graphs)
            engine.observer = _Snapshots()
            result = engine.run_batch(prompts, cap, 16, verify_width=width, budget=len(prompts) * width)
        _target_coverage(engine, result, fastpath.counters)
        runs[graphs] = engine, result, dict(fastpath.counters)
    (eager, plain, plain_counters), (engine, graphed, counters) = runs[False], runs[True]
    assert len(engine.rect.segments) == devices
    assert graphed["tokens"] == plain["tokens"] and graphed["kept"] == plain["kept"]
    _assert_bitwise(engine.observer.steps, eager.observer.steps, f"{kind} {mode} graphs")
    assert counters == plain_counters
    steps = len(graphed["steps"])
    assert graphed["verify_execution"]["steps"] == dict(replay=steps - 1, captured=1, eager=0)
    assert graphed["verify_execution"]["capture_failures"] == {} and graphed["verify_execution"]["capture_s"] > 0
    assert [s["verify_graph"] for s in graphed["steps"]] == ["captured"] + ["replay"] * (steps - 1)
    assert graphed["decode_s"] < graphed["wall_decode_s"]
    assert "verify_execution" not in plain and "verify_graph" not in plain["steps"][0]


# --- summary against a separate baseline ----------------------------------------------------------

def _record(seconds, tokens, steps=2, extra=None):
    step = dict(active_rows=[True], proposed=[15], accepted=[3], committed=[4], kept=[4], output_lengths=[5],
                token_budget=144, token_layer_work=100, full_width_token_layer_work=400, room_from_physical_inputs=10)
    result = dict(repeat=0, group=0, tokens=tokens, decode_s=seconds, e2e_s=seconds + 1, prefill_s=1.0,
                  committed_output_tokens=8, decode_committed_output_tokens=7, peak_allocated_bytes=[1024],
                  steps=[dict(step) for _ in range(steps)], **(extra or {}))
    return dict(status="complete", prompt_ids=["d"], prompt_hashes=["h"], results=[result])


def test_summary_against_the_baseline(tmp_path, capsys):
    from dflash.batch_sweep import summarize, write_json
    base_dir, run_dir = tmp_path / "base", tmp_path / "run"
    base_plan = _plan(capsys, "--mode", "dflash", "--batch-size", "16", "--documents", "32", "--models", "qwen3.5-9b")
    write_json(base_dir / "plan.json", base_plan)
    write_json(base_dir / "qwen3.5-9b/s8192/b16/dflash.json", _record(2.0, [[1, 2, 3]]))
    target = dict(target=dict(dtype="bfloat16", device_map_applied={"a": 0}, fastpath={"experts": "fast"}))
    write_json(base_dir / "qwen3.5-9b/manifest_dflash.json", dict(target=target))
    write_json(run_dir / "qwen3.5-9b/manifest_hardcut.json", dict(target=target))
    calls = dict(small=40, fused=64, grouped_mm=0, fallback=0)
    write_json(run_dir / "qwen3.5-9b/s8192/b16/hardcut.json", _record(1.0, [[1, 2, 3]], extra=dict(
        verify_width=9, moe_dispatch_observed=dict(candidate=dict(expected=calls, observed=calls)))))
    plan = _plan(capsys, "--mode", "hardcut", "--models", "qwen3.5-9b", "--baseline-dir", str(base_dir))
    summarize(run_dir, plan)
    row = next(csv.DictReader((run_dir / "summary.csv").open()))
    assert row["baseline_used"] == "True" and float(row["decode_tok_s_ratio_vs_baseline"]) == pytest.approx(2.0)
    assert float(row["step_cost_vs_baseline"]) == pytest.approx(0.5) and row["baseline_output_rows_equal"] == "1/1"
    assert int(row["baseline_steps"]) == 2 and float(row["token_layer_work_sum"]) == 200
    assert row["moe_candidate_small_calls"] == "40" and row["moe_teacher_small_calls"] == ""
    assert row["moe_candidate_fused_calls"] == "64" and row["moe_candidate_grouped_mm_calls"] == "0"
    assert "used" in (run_dir / "experiment_comparison.md").read_text()
    # A different MoE threshold in the baseline: no ratio, the reason recorded.
    write_json(base_dir / "plan.json", dict(base_plan, moe_dispatch=fastpath.moe_dispatch_policy(512)))
    summarize(run_dir, plan)
    row = next(csv.DictReader((run_dir / "summary.csv").open()))
    assert row["baseline_used"] == "False" and row["decode_tok_s_ratio_vs_baseline"] == ""
    assert "moe_dispatch" in row["baseline_reason"]
    assert "not used: moe_dispatch" in (run_dir / "experiment_comparison.md").read_text()
    # No baseline at all: the reason, no ratio.
    summarize(run_dir, dict(plan, comparison=None))
    assert "no --baseline-dir" in next(csv.DictReader((run_dir / "summary.csv").open()))["baseline_reason"]


# --- CUDA: bf16 kernels, Gemma-4 sliding + wide heads + MoE -----------------------------------------

def _cuda_prompts():
    generator = torch.Generator().manual_seed(9)
    return [torch.randint(0, EOS, (n,), generator=generator) for n in (20, 37, 9, 28)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="paged/ragged CUDA kernels")
@pytest.mark.parametrize("kind", ["qwen3", "qwen3.5", "gemma4"])
@pytest.mark.parametrize("mode", ["oracle-layer-cut", "oracle-only"])
def test_cuda_oracle_modes(kind, mode):
    """bf16: both policies complete with the audit on; kernel coverage of the packed parts; the teacher's
    calls stay out of the candidate counters."""
    target, draft = _cuda_pair(kind)
    prompts = _cuda_prompts()
    block, cap = 6, 40
    packed = mode == "oracle-only"
    engine = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=0 if packed else (3 if kind == "gemma4" else 2),
                               pack_from_first_layer=packed)
    for accept in ("verify", "force-oracle"):
        fastpath.counters.clear()
        result = engine.run_batch(prompts, cap, block, verify="split", teacher="cutoff", accept=accept,
                                  budget=12, audit=True)
        batch_sweep.check_split_coverage(engine, result, fastpath.counters, draft, [len(p) for p in prompts])
        batch_sweep.check_teacher_coverage(engine, result)
        steps = result["steps"]
        counts = engine.executor.counts()
        if packed:
            assert counts["attention"]["front"] == 0 and fastpath.counters.get("attention:flash_paged_target", 0) == 0
        assert all(len(t) == cap or t[-1] == EOS for t in result["tokens"])
        assert sum(result["label_agreement_counts"].values()) == sum(sum(s["active_rows"]) for s in steps)
        if accept == "force-oracle":
            assert all(s["raw_acceptance"][r] <= s["teacher_acceptance"][r]
                       for s in steps for r, live in enumerate(s["active_rows"]) if live)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="paged/ragged CUDA kernels")
@pytest.mark.parametrize("kind", ["qwen3", "qwen3.5", "gemma4"])
def test_cuda_hardcut(kind):
    """bf16: [B, 16] drafts, B x w verify on the paged kernels every step, expert calls on the rule."""
    target, draft = _cuda_pair(kind)
    prompts = _cuda_prompts()
    width, cap = 3, 40
    engine = OracleBatchEngine(target, draft, eos_ids=[EOS])
    fastpath.counters.clear()
    result = engine.run_batch(prompts, cap, 16, verify_width=width, budget=len(prompts) * width)
    steps = len(result["steps"])
    attention = sum(k != "linear_attention" for k in engine.config.layer_types)
    c = fastpath.counters
    assert c.get("attention:flash_paged_target", 0) + c.get("attention:masked_paged_target", 0) == steps * attention
    assert result["draft_block_shapes"] == [(len(prompts), 16)]
    assert all(s["actual_verify_tokens"] == len(prompts) * width for s in result["steps"])
    if engine.moe_layers:
        batch_sweep.check_moe_dispatch((engine.moe_layers, engine.top_k), [len(p) for p in prompts],
                                       [s["moe_expected_calls"] for s in result["steps"]], c, "hardcut")


class _DeviceScriptedDraft(ScriptedDraft):
    """ScriptedDraft whose inputs and logits live on the engine's device."""

    def forward(self, target_hidden, noise_embedding, position_ids, past_key_values, use_cache):
        starts = position_ids[:, -noise_embedding.shape[1]].tolist()
        self.starts = [s - n for s, n in zip(starts, self.prompt_lengths)]
        return noise_embedding.new_zeros(noise_embedding.shape)

    def compute_logits(self, hidden, head):
        return super().compute_logits(hidden, head).to(hidden.device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="paged/ragged CUDA kernels")
@pytest.mark.parametrize("kind", ["qwen3.5", "gemma4"])
def test_cuda_hardcut_equals_a_block_w_engine(kind):
    """bf16, real kernels (Gemma-4: sliding storage past two windows, wide heads, MoE): with drafts that do
    not depend on the block width, hardcut 16 -> w and the baseline engine at block w agree bitwise on the
    tokens, the KV, the GDN state and the next features after every step."""
    target, base = _cuda_pair(kind)
    prompts = _cuda_prompts()
    width, cap = 4, 40
    reference = BatchEngine(target, None, eos_ids=[EOS]).run_batch(prompts, cap, 1)["tokens"]
    draft = _DeviceScriptedDraft(base, [len(p) for p in prompts], _independent(reference)).to("cuda")
    baseline = BatchEngine(target, draft, eos_ids=[EOS])
    baseline.observer = _Snapshots()
    expected = baseline.run_batch(prompts, cap, width)
    engine = OracleBatchEngine(target, draft, eos_ids=[EOS])
    engine.observer = _Snapshots()
    result = engine.run_batch(prompts, cap, 16, verify_width=width, budget=len(prompts) * width)
    assert result["tokens"] == expected["tokens"] and result["kept"] == expected["kept"]
    assert result["draft_block_shapes"] == [(len(prompts), 16)]
    _assert_bitwise(engine.observer.steps, baseline.observer.steps, f"{kind} hardcut")
