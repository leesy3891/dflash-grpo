import argparse
import json

import pytest
import torch

from dflash.batch_sweep import batch_sizes, main, positive_int, summarize, write_json


def test_batch_grid(capsys):
    assert main(["--context-lengths", "8k", "16384", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert len(plan["conditions"]) == 4 * 2 * 2 * 32  # four models by default, Gemma-4 included
    assert plan["batch_sizes"] == list(range(1, 33))
    assert plan["context_lengths"] == [8192, 16384]
    assert batch_sizes(["1,2,4", "8-10", "2"]) == [1, 2, 4, 8, 9, 10]


@pytest.mark.parametrize("value", ["0", "-1", "bad", "2-1", "1-2-3", "1,"])
def test_reject_invalid_batch(value):
    with pytest.raises(argparse.ArgumentTypeError):
        batch_sizes([value])


def test_summary_keeps_oom_and_pending(tmp_path):
    plan = {"conditions": [dict(model="test", context_length=8192, batch_size=b, mode="ar") for b in (1, 2)]}
    write_json(tmp_path / "test/s8192/b1/ar.json", dict(status="oom", error="capacity"))
    assert summarize(tmp_path, plan) == {"oom": 1, "pending": 1}
    assert "capacity" in (tmp_path / "summary.csv").read_text()


def test_summary_records_output_differences(tmp_path):
    plan = {"conditions": [dict(model="test", context_length=8192, batch_size=2, mode=mode)
                           for mode in ("ar", "dflash")]}
    for mode, tokens in (("ar", [[1, 2], [3, 4]]), ("dflash", [[1, 2], [3, 5]])):
        write_json(tmp_path / f"test/s8192/b2/{mode}.json", dict(status="complete", prompt_hashes=["a", "b"],
            results=[dict(tokens=tokens, peak_allocated_bytes=[1024])]))
    summarize(tmp_path, plan)
    comparison = json.loads((tmp_path / "output_comparison.json").read_text())[0]
    assert comparison["prompt_hashes_equal"]
    assert not comparison["output_tokens_equal"]
    assert comparison["matching_rows"] == 1
    assert comparison["mismatches"][0]["first_difference_output_index"] == 1


def test_documents_must_fill_every_batch():
    with pytest.raises(SystemExit):
        main(["--context-lengths", "8k", "--batch-sizes", "1,2,3", "--documents", "4", "--dry-run"])


def test_document_groups_are_pooled_and_weighted_per_document(tmp_path, capsys):
    assert main(["--context-lengths", "8k", "--batch-sizes", "1,2", "--documents", "2", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["documents"] == 2
    plan = {"conditions": [dict(model="test", context_length=8192, batch_size=1, mode=mode) for mode in ("ar", "dflash")]}

    def group(index, accepted, kept, seconds):
        # One document per group; `kept` tokens per step after a first token from prefill.
        lengths = [1 + sum(kept[:i + 1]) for i in range(len(kept))]
        return dict(repeat=0, group=index, tokens=[list(range(lengths[-1]))], decode_s=seconds, e2e_s=seconds,
            prefill_s=0.0, committed_output_tokens=lengths[-1], decode_committed_output_tokens=lengths[-1] - 1,
            peak_allocated_bytes=[1024],
            steps=[dict(active_rows=[True], proposed=[15], accepted=[a], committed=[k], kept=[k], output_lengths=[n])
                   for a, k, n in zip(accepted, kept, lengths)])
    # Document 0: 3 of 15 on its only step. Document 1: two early steps at 0 of 15,
    # then one step past the early window at 15 of 15.
    results = [group(0, [3], [4], 1.0), group(1, [0, 0, 15], [1023, 1, 16], 3.0)]
    for mode in ("ar", "dflash"):
        write_json(tmp_path / f"test/s8192/b1/{mode}.json", dict(status="complete", prompt_ids=["a", "b"],
            prompt_hashes=["a", "b"], results=results))
    summarize(tmp_path, plan)
    import csv
    row = list(csv.DictReader((tmp_path / "summary.csv").open()))[1]
    assert int(row["steps"]) == 4 and int(row["documents"]) == 2
    assert float(row["decode_tok_s"]) == pytest.approx((4 + 1040) / 4.0)
    assert float(row["acceptance"]) == pytest.approx(18 / 60)
    assert float(row["acceptance_doc_mean"]) == pytest.approx((3 / 15 + 15 / 45) / 2)
    assert float(row["acceptance_early_doc_mean"]) == pytest.approx((3 / 15 + 0) / 2)
    documents = list(csv.DictReader((tmp_path / "document_acceptance.csv").open()))
    assert [d["document_id"] for d in documents] == ["a", "b"]
    assert [d["output_tokens"] for d in documents] == ["5", "1041"]
    assert json.loads((tmp_path / "output_comparison.json").read_text())[0]["matching_rows"] == 2


@pytest.mark.parametrize("kind", ["qwen3", "qwen3.5"])
def test_natural_batch_32_with_current_fastpath(kind):
    from test_batch_engine import _target, _draft, EOS
    from dflash.batch import BatchEngine
    from dflash.fastpath import install

    target, draft = _target(kind), _draft(True)
    install(target)
    generator = torch.Generator().manual_seed(41)
    prompts = [torch.randint(0, EOS, (6 + i % 4,), generator=generator) for i in range(32)]
    engine = BatchEngine(target, draft, eos_ids=[EOS])
    ar = engine.run_batch(prompts, 12, 1, natural_eos=True)
    speculative = engine.run_batch(prompts, 12, 4, natural_eos=True)
    assert ar["tokens"] == speculative["tokens"]
    assert len(speculative["tokens"]) == 32
    for tokens in speculative["tokens"]:
        assert EOS not in tokens[:-1]
    assert all(s["ghost_committed_tokens"] == 0 for s in speculative["steps"])
