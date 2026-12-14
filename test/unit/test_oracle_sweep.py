"""batch_sweep with oracle modes: plan identity, refused combinations, summary."""
import csv
import json

import pytest

from dflash.batch_sweep import main, summarize, write_json

LOCAL = ["--models", "qwen3.5-9b", "gemma-4-26b-a4b"]  # configs on local disk, no hub access


def _plan(capsys, *extra):
    assert main(["--context-lengths", "8k", "--batch-sizes", "1,2", *extra, "--dry-run"]) == 0
    return json.loads(capsys.readouterr().out)


def test_baseline_plan_is_unchanged(capsys):
    plan = _plan(capsys)
    assert "oracle" not in plan and "prefix_diagnostic_steps" not in plan
    assert plan["modes"] == ["ar", "dflash"]


def test_draft_device_is_in_the_plan_only_when_moved(capsys):
    assert "draft_device" not in _plan(capsys)  # batch2 plans stay identical at the default
    assert _plan(capsys, "--draft-device", "2")["draft_device"] == 2


def test_split_plan_records_exit_layers(capsys):
    plan = _plan(capsys, *LOCAL, "--modes", "ar", "dflash", "dflash-split")
    oracle = plan["oracle"]
    # L_e = floor(L / 3) (ORACLE_HARDCUT.md; the earlier rule was ceil(L / 3): 11 for 32 layers)
    assert oracle["layers"] == {"qwen3.5-9b": dict(num_layers=32, exit_layer=10),
                                "gemma-4-26b-a4b": dict(num_layers=30, exit_layer=10)}
    assert oracle["layer_cut_n"] == 3 and oracle["exit_rule"] == "floor(num_layers / n)"
    assert oracle["acquisition_excluded"]
    plan = _plan(capsys, *LOCAL, "--modes", "dflash-split", "--layer-cut-n", "4")
    assert {k: m["exit_layer"] for k, m in plan["oracle"]["layers"].items()} == {"qwen3.5-9b": 8, "gemma-4-26b-a4b": 7}
    assert oracle["source"] is None  # no labels used by a split control
    plan = _plan(capsys, *LOCAL, "--modes", "dflash-split", "--oracle-exit-layer", "8")
    assert {m["exit_layer"] for m in plan["oracle"]["layers"].values()} == {8}


def test_oracle_plan_pins_the_trace(capsys, tmp_path):
    from dflash.oracle import trace_path, write_trace
    for model in ("qwen3.5-9b",):
        for batch in (1, 2):
            write_trace(trace_path(tmp_path, model, 8192, batch), dict(schema="dflash.oracle_trace/1", groups=[]))
    args = ["--models", "qwen3.5-9b", "--modes", "dflash-oracle", "--oracle-trace-dir", str(tmp_path)]
    plan = _plan(capsys, *args)
    assert plan["oracle"]["validation"] == "strict" and plan["oracle"]["source"] == "trace-replay"
    digest = plan["oracle"]["trace_digest"]
    assert _plan(capsys, *args, "--oracle-validation", "minimal")["oracle"]["validation"] == "minimal"
    write_trace(trace_path(tmp_path, "qwen3.5-9b", 8192, 2), dict(schema="dflash.oracle_trace/1", groups=[{}]))
    assert _plan(capsys, *args)["oracle"]["trace_digest"] != digest  # a changed trace is a different plan


def test_teacher_plan_needs_no_trace(capsys):
    plan = _plan(capsys, "--models", "qwen3.5-9b", "--modes", "dflash", "dflash-split", "dflash-teacher-control",
                 "dflash-oracle", "--oracle-source", "teacher")
    oracle = plan["oracle"]
    assert oracle["source"] == "teacher" and "trace_dir" not in oracle and "validation" not in oracle
    assert "subtracted" in oracle["timing_policy"] and "not forced" in oracle["commit_policy"]
    assert oracle["layers"]["qwen3.5-9b"] == dict(num_layers=32, exit_layer=10)
    assert {c["mode"] for c in plan["conditions"]} == {"dflash", "dflash-split", "dflash-teacher-control", "dflash-oracle"}


@pytest.mark.parametrize("extra", [
    ["--modes", "ar", "--oracle-exit-layer", "3"],
    ["--modes", "dflash-oracle"],
    ["--modes", "dflash", "--oracle-trace-dir", "x"],
    ["--modes", "dflash", "--oracle-validation", "strict"],
    ["--modes", "ar", "--oracle-source", "trace-replay"],
    ["--modes", "dflash", "ar", "--oracle-collect-dir", "x"],
    ["--modes", "dflash", "--oracle-collect-dir", "x", "--repeats", "2"],
    ["--modes", "dflash-split", "--block-size", "1"],
    ["--modes", "dflash-split", "--gdn-rollback", "snapshot"],
    ["--modes", "dflash-split", "--oracle-exit-layer", "3", "--layer-cut-n", "2"],
    ["--modes", "dflash-split", "--oracle-exit-layer", "32"],
    ["--modes", "dflash-split", "--layer-cut-n", "1"],
    ["--modes", "dflash-split", "--layer-cut-n", "33"],
    ["--modes", "dflash-split", "--layer-cut-n", "0"],
    ["--modes", "dflash-split", "--oracle-exit-fraction", "0.5"],
    ["--modes", "ar", "--layer-cut-n", "3"],
    ["--modes", "ar", "dflash", "--prefix-diagnostic-steps", "8"],
    ["--modes", "dflash-oracle", "--oracle-trace-dir", "/nonexistent"],
    ["--modes", "dflash-teacher-control"],
    ["--modes", "dflash", "--oracle-source", "teacher"],
    ["--modes", "dflash-oracle", "--oracle-source", "teacher", "--oracle-trace-dir", "x"],
    ["--modes", "dflash-oracle", "--oracle-source", "teacher", "--oracle-validation", "strict"],
    ["--modes", "dflash", "--oracle-source", "teacher", "--oracle-collect-dir", "x"],
    ["--modes", "dflash-oracle", "--oracle-source", "teacher", "--prefix-diagnostic-steps", "4"],
    ["--modes", "dflash-oracle", "--oracle-source", "oracle"],
    ["--modes", "dflash", "--draft-device", "3"],
    ["--modes", "dflash", "--draft-device", "-1"],
])
def test_refused_before_any_model_loads(extra):
    with pytest.raises(SystemExit):
        main(["--context-lengths", "8k", "--batch-sizes", "1", "--models", "qwen3.5-9b", *extra, "--dry-run"])


def _result(tokens, seconds, back, full_back, group=0):
    steps = [dict(active_rows=[True], proposed=[15], accepted=[3], committed=[4], kept=[4], output_lengths=[5],
                  front_layer_token_work=11 * 16, back_layer_token_work=back, full_back_layer_token_work=full_back,
                  back_logical_tokens=4, finished_row_tokens=0, gdn_conv_padded_tokens=0,
                  wide_attention_padded_tokens=0, moe_back_path=None, moe_front_path=None,
                  oracle_lookup_s=1e-5, oracle_validation_s=2e-5)]
    return dict(repeat=0, group=group, tokens=tokens, decode_s=seconds, e2e_s=seconds, prefill_s=0.0,
                committed_output_tokens=5, decode_committed_output_tokens=4, peak_allocated_bytes=[1024], steps=steps,
                oracle_exit_layer=11, target_num_layers=32)


def test_summary_compares_split_and_oracle_with_full_width(tmp_path):
    modes = ("ar", "dflash", "dflash-split", "dflash-oracle")
    plan = {"oracle": {"source": "trace-replay"},
            "conditions": [dict(model="m", context_length=8192, batch_size=b, mode=mode) for b in (1, 2) for mode in modes]}
    tokens = [[1, 2, 3, 4, 5]]
    for mode, seconds, kind in (("ar", 4.0, None), ("dflash", 1.0, None), ("dflash-split", 1.05, "split_control"),
                                ("dflash-oracle", 0.8, "oracle_replay_performance")):
        back = 21 * 4 if mode == "dflash-oracle" else 21 * 16
        write_json(tmp_path / f"m/s8192/b1/{mode}.json", dict(status="complete", prompt_hashes=["a"],
            prompt_ids=["d"], measurement_kind=kind, results=[_result(tokens, seconds, back, 21 * 16)]))
    write_json(tmp_path / "m/s8192/b2/dflash-oracle.json", dict(status="oracle_mismatch",
        oracle_mismatch=dict(kind="draft_block", step=7, row=1), error="..."))
    counts = summarize(tmp_path, plan)
    assert counts["oracle_mismatch"] == 1
    rows = {(r["batch_size"], r["mode"]): r for r in csv.DictReader((tmp_path / "summary.csv").open())}
    oracle = rows[("1", "dflash-oracle")]
    assert float(oracle["decode_tok_s_ratio_vs_dflash"]) == pytest.approx(1 / 0.8)
    assert float(oracle["step_cost_vs_dflash"]) == pytest.approx(0.8)
    assert float(oracle["token_gain_vs_dflash"]) == pytest.approx(1.0)
    assert float(oracle["back_token_ratio"]) == pytest.approx(4 / 16)
    assert float(rows[("1", "dflash-split")]["back_token_ratio"]) == pytest.approx(1.0)
    assert rows[("2", "dflash-oracle")]["oracle_mismatch"] == "draft_block"
    table = (tmp_path / "oracle_comparison.md").read_text()
    assert "oracle_mismatch (draft_block)" in table and "oracle_replay_performance" in table
    comparisons = json.loads((tmp_path / "output_comparison.json").read_text())
    replay = [c for c in comparisons if c.get("mode") == "dflash-oracle"]
    assert {c["reference_mode"] for c in replay} == {"dflash", "ar"} and all(c["output_tokens_equal"] for c in replay)
    documents = list(csv.DictReader((tmp_path / "document_acceptance.csv").open()))
    assert len(documents) == 3  # dflash, dflash-split, dflash-oracle at B=1


def test_summary_of_plain_records_has_no_oracle_columns(tmp_path):
    plan = {"conditions": [dict(model="m", context_length=8192, batch_size=1, mode=m) for m in ("ar", "dflash")]}
    for mode in ("ar", "dflash"):
        write_json(tmp_path / f"m/s8192/b1/{mode}.json", dict(status="complete", prompt_hashes=["a"],
            results=[_result([[1, 2]], 1.0, 1, 1)]))
    summarize(tmp_path, plan)
    header = (tmp_path / "summary.csv").read_text().splitlines()[0]
    assert "vs_dflash" not in header and "back_token_ratio" not in header
    assert not (tmp_path / "oracle_comparison.md").exists()


def test_summary_of_teacher_runs(tmp_path):
    modes = ("dflash", "dflash-split", "dflash-teacher-control", "dflash-oracle")
    plan = {"oracle": {"source": "teacher"},
            "conditions": [dict(model="m", context_length=8192, batch_size=1, mode=mode) for mode in modes]}
    for mode, seconds, kind in (("dflash", 1.0, None), ("dflash-split", 1.05, "split_control"),
                                ("dflash-teacher-control", 1.1, "teacher_control"),
                                ("dflash-oracle", 0.8, "oracle_teacher_performance")):
        result = _result([[1, 2, 3, 4, 5]], seconds, 21 * (4 if mode == "dflash-oracle" else 16), 21 * 16)
        if kind and kind.startswith(("teacher", "oracle_teacher")):
            result.update(oracle_teacher_excluded_s=0.9, wall_decode_s=seconds + 0.9,
                          label_agreement_counts=dict(equal=3, shorter=1, past=0, longer=0))
        write_json(tmp_path / f"m/s8192/b1/{mode}.json", dict(status="complete", prompt_hashes=["a"],
            prompt_ids=["d"], measurement_kind=kind, results=[result]))
    summarize(tmp_path, plan)
    rows = {r["mode"]: r for r in csv.DictReader((tmp_path / "summary.csv").open())}
    assert float(rows["dflash-oracle"]["decode_tok_s_ratio_vs_dflash"]) == pytest.approx(1 / 0.8)
    assert float(rows["dflash-oracle"]["label_equal_fraction"]) == pytest.approx(0.75)
    assert float(rows["dflash-teacher-control"]["oracle_teacher_excluded_s"]) == pytest.approx(0.9)
    assert rows["dflash-split"]["label_equal_fraction"] == ""
    table = (tmp_path / "oracle_comparison.md").read_text()
    assert "teacher verify of each step" in table and "label =" in table and "0.7500" in table
