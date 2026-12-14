"""Schedulers 'evict' and 'admit' on OracleBatchEngine (dcut, oracle-only, oracle-layer-cut), on the
tiny fp32 models of test_batch_engine / test_oracle.

The verify of these modes is lossless on fp32 (the candidate commits its own greedy check), so every
run must give the AR greedy output. Under 'evict' the live rows at each step are the static run's, so
the per-request accepted lengths must match the static run's too (a misplaced drafter history or
context row changes only what the drafter proposes). The drafter is the real tiny one: the scripted
drafters of test_oracle key on the batch row, which a slot is not.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=.:test/unit:<test_deps> python -m pytest -p no:cacheprovider test/unit/test_oracle_cb.py -q
"""

import pytest
import torch

from dflash import dcut, fastpath
from dflash.batch import BatchEngine
from dflash.oracle import OracleBatchEngine
from test_batch_engine import EOS, _draft
from test_oracle import NATURAL_LENGTHS, NATURAL_SEED, _make_target, _prompts

LENGTHS = (20, 23, 17, 26, 19, 22, 18)
BLOCK, CAP = 6, 30
MODES = ("oracle-only", "oracle-layer-cut", "dcut")


def _engine(mode, target, draft, **kwargs):
    if mode == "oracle-layer-cut":
        return OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=2, **kwargs)
    return OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=0, pack_from_first_layer=True, **kwargs)


def _options(mode, rows):
    if mode == "dcut":
        # 'auto' with a cost table for every live count the run can see.
        table = {bs: [10.0 + bs + k for k in dcut.keep_counts(rows, BLOCK - 1, "cpu").tolist()[bs]]
                 for bs in range(1, rows + 1)}
        selector = dcut.Selector("auto", BLOCK - 1, "cpu", max_bs=rows, costs_by_bs=table)
        return dict(verify="split", dcut=selector, budget=4 * rows, finished_width=1)
    return dict(verify="split", teacher="cutoff", budget=4 * rows, finished_width=1)


def _setup(kind, lengths=LENGTHS, seed=3, natural=False):
    target = _make_target(kind)
    if kind == "qwen3.5-moe":
        fastpath.install(target)
    prompts = _prompts(lengths, seed)
    reference = BatchEngine(target, None, eos_ids=[EOS]).run_batch(prompts, CAP, 1, natural_eos=natural)["tokens"]
    return target, _draft(False), prompts, reference


@pytest.mark.parametrize("kind", ["qwen3", "qwen3.5", "qwen3.5-moe"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("buckets", [None, (1, 2, 4)])
def test_evict_matches_static(kind, mode, buckets):
    target, draft, prompts, reference = _setup(kind)
    static = _engine(mode, target, draft).run_batch(prompts, CAP, BLOCK, **_options(mode, len(prompts)))
    evict = _engine(mode, target, draft, scheduler="evict", evict_buckets=buckets).run_batch(
        prompts, CAP, BLOCK, **_options(mode, len(prompts)))
    assert static["tokens"] == reference and evict["tokens"] == reference
    assert evict["kept"] == static["kept"]
    sizes = [s["physical_rows"] for s in evict["steps"]]
    assert sizes[0] == len(prompts) and sizes[-1] < len(prompts) and sizes == sorted(sizes, reverse=True)
    if buckets is not None:
        assert set(sizes) <= set(buckets) | {len(prompts)}
    assert evict["static_finished_rows"] == "evicted" and evict["compactions"]
    for s, t in zip(evict["steps"], static["steps"]):
        assert s["active_rows"] == t["active_rows"] and s["raw_acceptance"] == t["raw_acceptance"]
        # Per request; a request outside the physical batch has no width.
        assert [w is None for w in s["verify_widths"]] == [r not in s["slot_requests"] for r in range(len(prompts))]
        assert s["packed_input_tokens" if mode != "oracle-layer-cut" else "suffix_input_tokens"] == sum(
            w for w in s["verify_widths"] if w is not None)
        if mode == "dcut":
            assert s["dcut_keep_lens"] == t["dcut_keep_lens"] and s["dcut_bs"] == t["dcut_bs"]
        else:
            assert s["teacher_acceptance"] == t["teacher_acceptance"]


@pytest.mark.parametrize("kind", ["qwen3.5", "qwen3.5-moe"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("rows", [2, 3])
def test_admit_matches_greedy(kind, mode, rows):
    target, draft, prompts, reference = _setup(kind)
    result = _engine(mode, target, draft, scheduler="admit").run_batch(prompts, CAP, BLOCK, rows=rows,
                                                                       **_options(mode, rows))
    assert result["tokens"] == reference
    assert [a["request"] for a in result["admissions"]] == list(range(rows, len(prompts)))
    assert all(s["physical_rows"] <= rows for s in result["steps"])
    assert result["decode_committed_output_tokens"] == sum(map(len, result["tokens"])) - len(prompts)
    for s in result["steps"]:
        assert len(s["active_rows"]) == len(prompts)
        live = [r for r in s["slot_requests"] if s["active_rows"][r]]
        assert sum(s["active_rows"]) == len(live)
        if mode == "dcut":
            assert s["dcut_bs"] == len(live)
    # With a drafter history that matches the static run's, a request's acceptance does not depend
    # on who shares its batch under the teacher modes (the teacher's labels are per row).
    if mode != "dcut":
        static = _engine(mode, target, draft).run_batch(prompts, CAP, BLOCK, **_options(mode, len(prompts)))
        assert result["kept"] == static["kept"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("scheduler", ["evict", "admit"])
def test_natural_eos(mode, scheduler):
    target, draft, prompts, reference = _setup("qwen3.5", NATURAL_LENGTHS, NATURAL_SEED, natural=True)
    rows = 3 if scheduler == "admit" else None
    result = _engine(mode, target, draft, scheduler=scheduler).run_batch(
        prompts, CAP, BLOCK, natural_eos=True, rows=rows, **_options(mode, rows or len(prompts)))
    assert result["tokens"] == reference


def test_refuses_traces_and_hardcut():
    target, draft, prompts, _ = _setup("qwen3.5")
    engine = OracleBatchEngine(target, draft, eos_ids=[EOS], scheduler="evict")
    with pytest.raises(ValueError):
        engine.run_batch(prompts, CAP, BLOCK, verify="full", verify_width=3)
    from dflash.oracle import TraceCollector
    with pytest.raises(ValueError):
        engine.run_batch(prompts, CAP, BLOCK, verify="full", collector=TraceCollector())


def _plan(capsys, *extra):
    from dflash.batch_sweep import main
    import json
    assert main(["--context-length", "8k", "--models", "qwen3.5-9b", *extra, "--dry-run"]) == 0
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("mode", ["dflash", "dcut", "oracle-only", "oracle-layer-cut"])
@pytest.mark.parametrize("scheduler", ["evict", "admit"])
def test_sweep_plans(capsys, mode, scheduler):
    plan = _plan(capsys, "--mode", mode, "--batch-size", "16", "--documents", "32", "--scheduler", scheduler,
                 "--evict-buckets", "exact")
    assert plan["scheduler"] == scheduler and plan["evict_buckets"] == "exact"
    assert plan["cb_effects"] == dict(evict=True, admit=scheduler == "admit")
    assert plan["static_finished_rows"] == "evicted"
    if mode != "dflash":
        e = plan["experiment"]
        assert e["finished_row_policy"] == "evicted" and e["groups"] == (1 if scheduler == "admit" else 2)
    static = _plan(capsys, "--mode", mode, "--batch-size", "16", "--documents", "32")
    assert "scheduler" not in static and static["static_finished_rows"] == "computed_and_frozen"
    if mode != "dflash":
        assert "scheduler" not in static["experiment"]


@pytest.mark.parametrize("extra", [["--mode", "hardcut", "--scheduler", "evict"],
                                   ["--mode", "dflash", "--scheduler", "admit", "--batch-size", "16"],
                                   ["--mode", "dflash-split", "--scheduler", "evict"]])
def test_sweep_refuses(extra):
    from dflash.batch_sweep import main
    with pytest.raises(SystemExit):
        main(["--context-length", "8k", "--models", "qwen3.5-9b", *extra, "--dry-run"])
