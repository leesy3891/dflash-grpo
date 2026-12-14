"""D-cut (dflash/dcut.py, ``--mode dcut``) against vLLM PR #47131; the AR graphs; the steady-state slice.

The PR's functions are transcribed below and are the reference: the selector's keep lengths must be
bitwise theirs on the same inputs. Engine tests use the tiny fp32 models of test_batch_engine /
test_oracle on CPU (every token difference is a logic error); CUDA tests (bf16, graphs) are skipped
without a GPU:

    CUDA_VISIBLE_DEVICES= python -m pytest test/unit/test_dcut.py -q
    CUDA_VISIBLE_DEVICES=<idle GPU UUIDs> python -m pytest test/unit/test_dcut.py -q -k cuda
"""
import ast
import csv
import inspect
import json
import math
import textwrap
from types import SimpleNamespace

import pytest
import torch

from test_batch_engine import EOS, _draft
from test_oracle import (NATURAL_LENGTHS, NATURAL_SEED, PROMPT_LENGTHS, ScriptedDraft, _Snapshots, _assert_bitwise,
                         _make_target, _prompts)
from test_oracle_hardcut import (_cuda_graph_pair, _cuda_prompts, _decode_calls, _independent, _mlp_tokens, _plan,
                                 _resume, _target_coverage)

from dflash import batch_sweep, dcut, fastpath
from dflash.batch import BatchEngine
from dflash.oracle import OracleBatchEngine

KINDS = ["qwen3", "qwen3.5", "qwen3.5-moe"]
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]


@pytest.fixture(autouse=True)
def default_moe_threshold():
    yield
    fastpath.set_max_dense_pairs(batch_sweep.DEFAULT_MOE_MAX_DENSE_PAIRS)
    fastpath.set_moe_large_kernel("fused")
    assert fastpath.MOE_FORCED_PATH is None


# --- vLLM PR #47131, transcribed -----------------------------------------------------------------
# Source: https://github.com/vllm-project/vllm/pull/47131 at head 1d2f1f560892e97124a51b0d2efa400fafdec257:
# vllm/v1/spec_decode/dflash.py (DFlashProposer: the greedy logprob of _sample_draft_tokens,
# _select_dcut_keep_lens, _get_dcut_keep_count, profile_dcut_cost_table, _get_dcut_profile_batch_sizes) and
# vllm/v1/core/sched/scheduler.py (_dcut_truncate). Copyright contributors to the vLLM project, licensed
# under the Apache License, Version 2.0 (SPDX-License-Identifier: Apache-2.0). The method bodies are
# verbatim except: ``self`` is a stub holding the attributes they read, the fallback branch's
# ``logger.warning_once`` call is left out, and profile_dcut_cost_table takes the per-entry costs from
# ``costs`` instead of measuring them (_profile_dcut_full_cost_ms) and does not log the table.

_DCUT_FALLBACK_RATIO = 3 / 4
_DCUT_RATIO_NUMS = (1, 2, 3, 4)


class PRProposer:
    def __init__(self, *, device, num_speculative_tokens, dflash_dcut, max_batch_size, cudagraph_capture_sizes):
        self.device = torch.device(device)
        self.num_speculative_tokens = num_speculative_tokens
        self.speculative_config = SimpleNamespace(dflash_dcut=dflash_dcut)
        self.max_batch_size = max_batch_size
        self._runner = SimpleNamespace(max_num_reqs=max_batch_size)
        self.compilation_config = SimpleNamespace(cudagraph_capture_sizes=cudagraph_capture_sizes)
        self._dcut_costs_by_bs: dict[int, torch.Tensor] = {}

    def token_logprobs(self, logits, draft_token_ids):
        # _sample_draft_tokens, greedy sampling (draft_probs is None)
        token_logprobs = (
            logits.gather(1, draft_token_ids.unsqueeze(1)).squeeze(1).float()
            - torch.logsumexp(logits, dim=-1).float()
        )
        return token_logprobs.view(-1, self.num_speculative_tokens)

    def _select_dcut_keep_lens(self, logprobs: torch.Tensor) -> torch.Tensor:
        bs, num_draft_tokens = logprobs.shape
        cumlogprobs = logprobs.cumsum(dim=1).flatten()
        profile_bs = min((x for x in self._dcut_costs_by_bs if x >= bs), default=None)
        if profile_bs is None:
            dcut = self.speculative_config.dflash_dcut
            if dcut == "auto":
                dcut = _DCUT_FALLBACK_RATIO
            num_keep_draft_tokens = self._get_dcut_keep_count(
                bs, num_draft_tokens, float(dcut)
            )
            _, top_indices = torch.topk(cumlogprobs, k=num_keep_draft_tokens)
            updates = torch.ones_like(top_indices, dtype=torch.int32)
        else:
            keep_counts = self._dcut_keep_counts[bs]
            costs = self._dcut_costs_by_bs[profile_bs]
            sorted_logprobs, top_indices = torch.sort(cumlogprobs, descending=True)
            prefix_scores = torch.cumsum(torch.exp(sorted_logprobs), dim=0)
            candidate_scores = torch.zeros_like(costs)
            valid = keep_counts > 0
            candidate_scores[valid] = prefix_scores[keep_counts[valid] - 1]
            num_keep_draft_tokens = keep_counts[torch.argmax(candidate_scores / costs)]
            updates = (
                torch.arange(bs * num_draft_tokens, device=self.device)
                < num_keep_draft_tokens
            ).to(torch.int32)
        keep_lens = torch.zeros((bs,), dtype=torch.int32, device=self.device)
        keep_lens.scatter_add_(0, top_indices // num_draft_tokens, updates)
        return keep_lens

    @staticmethod
    def _get_dcut_keep_count(bs: int, num_draft_tokens: int, ratio: float) -> int:
        return max(0, math.ceil(bs * (num_draft_tokens + 1) * ratio) - bs)

    def profile_dcut_cost_table(self, costs) -> None:
        costs_by_bs: dict[int, list[tuple[int, float]]] = {}
        max_bs = min(self.max_batch_size, self._runner.max_num_reqs)
        bs_range = torch.arange(max_bs + 1, device=self.device, dtype=torch.long)[
            :, None
        ]
        ratio_nums = torch.tensor(
            _DCUT_RATIO_NUMS, device=self.device, dtype=torch.long
        )
        keep_counts = torch.div(
            bs_range * (self.num_speculative_tokens + 1) * ratio_nums + 3,
            4,
            rounding_mode="floor",
        )
        self._dcut_keep_counts = torch.clamp(keep_counts - bs_range, min=0)
        for bs in self._get_dcut_profile_batch_sizes():
            entries: list[tuple[int, float]] = []
            full_draft_tokens = bs * (1 + self.num_speculative_tokens)
            self._dcut_costs_by_bs[bs] = torch.ones(
                len(_DCUT_RATIO_NUMS), dtype=torch.float32, device=self.device
            )
            for keep_count in self._dcut_keep_counts[bs].tolist():
                target_tokens = bs + keep_count
                cost = costs(
                    bs=bs,
                    target_tokens=target_tokens,
                    draft_tokens=full_draft_tokens,
                )
                entries.append((keep_count, cost))
            costs_by_bs[bs] = entries
            self._dcut_costs_by_bs[bs] = torch.tensor(
                [x[1] for x in entries], dtype=torch.float32, device=self.device
            )

    def _get_dcut_profile_batch_sizes(self) -> tuple[int, ...]:
        full_tokens_per_req = 1 + self.num_speculative_tokens
        max_bs = min(self.max_batch_size, self._runner.max_num_reqs)
        capture_sizes = self.compilation_config.cudagraph_capture_sizes or []
        sizes = [
            capture_size // full_tokens_per_req
            for capture_size in capture_sizes
            if capture_size % full_tokens_per_req == 0
            and 0 < capture_size // full_tokens_per_req <= max_bs
        ]
        sizes.append(max_bs)
        return tuple(sorted(set(sizes)))


class PRScheduler:
    def __init__(self):
        self._pending_dcut_kept_draft_tokens = 0
        self._pending_dcut_total_draft_tokens = 0

    def _dcut_truncate(self, spec_token_ids: list[int], keep_len: int) -> list[int]:
        actual_keep_len = min(keep_len, len(spec_token_ids))
        self._pending_dcut_kept_draft_tokens += actual_keep_len + 1
        self._pending_dcut_total_draft_tokens += len(spec_token_ids) + 1
        return spec_token_ids[:actual_keep_len]

# --- end of the transcription ----------------------------------------------------------------------


def _pair(device, n, max_bs, policy="auto", costs=None, capture_sizes=None):
    """The PR's proposer and ours on the same cost table (``costs(bs, target_tokens)``; None: no table)."""
    sizes = capture_sizes if capture_sizes is not None else dcut.vllm_capture_sizes(max_bs, n)
    pr = PRProposer(device=device, num_speculative_tokens=n, dflash_dcut=policy, max_batch_size=max_bs,
                    cudagraph_capture_sizes=sizes)
    table = None
    if costs is not None:
        pr.profile_dcut_cost_table(lambda bs, target_tokens, draft_tokens: costs(bs, target_tokens))
        table = {bs: pr._dcut_costs_by_bs[bs].tolist() for bs in pr._dcut_costs_by_bs}
    ours = dcut.Selector(policy, n, device, max_bs=max_bs, costs_by_bs=table)
    return pr, ours


def _same(pr, ours, logprobs):
    theirs = pr._select_dcut_keep_lens(logprobs)
    mine, record = ours.select(logprobs)
    assert mine.dtype == theirs.dtype == torch.int32 and torch.equal(mine, theirs), (mine, theirs)
    return mine, record


def _smooth(bs, target_tokens):
    """A cost that grows with the target tokens, unequal between sizes."""
    return 5.0 + 0.37 * target_tokens ** 0.8 + 0.01 * bs


# --- the PR's unit tests (tests/v1/spec_decode/test_dcut.py), on both implementations ----------------

@pytest.mark.parametrize("bs,n,ratio,expected", [(8, 3, 1.0, 24), (4, 3, 0.5, 4), (8, 3, 0.0, 0), (8, 3, 0.1, 0),
                                                 (1, 3, 0.6, 2), (1, 3, 0.25, 0), (1, 3, 0.26, 1)])
def test_keep_count_pr_cases(bs, n, ratio, expected):
    assert PRProposer._get_dcut_keep_count(bs, n, ratio) == dcut.keep_count(bs, n, ratio) == expected


@pytest.mark.parametrize("spec,keep,kept,pending", [([10, 11, 12], 2, [10, 11], (3, 4)), ([10, 11, 12], 0, [], (1, 4)),
                                                    ([10, 11, 12], 3, [10, 11, 12], (4, 4)),
                                                    ([10, 11], 5, [10, 11], (3, 3))])
def test_truncate_pr_cases(spec, keep, kept, pending):
    """The scheduler keeps a row's first keep drafts; a row of ours verifies x[0 : 1 + keep]."""
    scheduler = PRScheduler()
    assert scheduler._dcut_truncate(spec, keep) == kept
    assert (scheduler._pending_dcut_kept_draft_tokens, scheduler._pending_dcut_total_draft_tokens) == pending
    block = [99] + spec  # the anchor, then the drafts
    assert block[:1 + min(keep, len(spec))][1:] == kept


def test_keep_ratio_sums_counts_as_the_pr():
    """The PR aggregates kept / total over summed counts ((1 + 1) + (3 + 1) over (3 + 1) + (3 + 1) for two
    requests): never a mean of per-step ratios. Finished rows (None) are not counted."""
    scheduler = PRScheduler()
    scheduler._dcut_truncate([10, 11, 12], 1)
    scheduler._dcut_truncate([20, 21, 22], 3)
    steps = [dict(dcut_num_draft_tokens=3, dcut_keep_lens=[1, None, 3])]
    assert dcut.keep_ratio(steps) == scheduler._pending_dcut_kept_draft_tokens / scheduler._pending_dcut_total_draft_tokens
    steps.append(dict(dcut_num_draft_tokens=3, dcut_keep_lens=[0]))
    assert dcut.keep_ratio(steps) == (2 + 4 + 1) / (4 + 4 + 4) != (6 / 8 + 1 / 4) / 2
    assert dcut.keep_ratio([dict(dcut_num_draft_tokens=3, dcut_keep_lens=[None])]) is None


# --- keep counts, profiled sizes, capture sizes -----------------------------------------------------

@pytest.mark.parametrize("n", [3, 7, 15])
def test_keep_counts_are_the_prs(n):
    pr, ours = _pair("cpu", n, 32, costs=_smooth)
    assert torch.equal(ours.keep_counts, pr._dcut_keep_counts)
    assert ours.keep_counts[16].tolist() == ([48, 112, 176, 240] if n == 15 else ours.keep_counts[16].tolist())
    assert dcut.keep_counts(16, 15, "cpu")[16].tolist() == [48, 112, 176, 240]  # T = 64, 128, 192, 256 at bs 16


@pytest.mark.parametrize("max_bs,n", [(1, 15), (4, 15), (16, 15), (32, 15), (16, 3), (5, 3), (16, 7)])
def test_profile_batch_sizes_are_the_prs(max_bs, n):
    pr, _ = _pair("cpu", n, max_bs)
    sizes = dcut.profile_batch_sizes(dcut.vllm_capture_sizes(max_bs, n), n, max_bs)
    assert sizes == pr._get_dcut_profile_batch_sizes()
    if (max_bs, n) == (16, 15):
        assert sizes == tuple(range(1, 17))
        assert dcut.describe("auto", 15, 16)["profile"]["batch_sizes"] == list(range(1, 17))


def test_capture_sizes_are_vllms():
    """vLLM 0.28's own VllmConfig._set_cudagraph_sizes on a stub config (no user sizes, balanced mode, no
    sequence parallelism): our default capture sizes are its."""
    vllm_config = pytest.importorskip("vllm.config.vllm")
    from vllm.config.compilation import CUDAGraphMode
    for seqs in (1, 2, 4, 16, 32, 256):
        for n in (3, 15):
            stub = SimpleNamespace(
                model_config=SimpleNamespace(enforce_eager=False),
                compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.PIECEWISE,
                                                   max_cudagraph_capture_size=None, cudagraph_capture_sizes=None,
                                                   post_init_cudagraph_sizes=lambda: None,
                                                   pass_config=SimpleNamespace(enable_sp=False)),
                scheduler_config=SimpleNamespace(max_num_seqs=seqs, max_num_batched_tokens=8192),
                num_speculative_tokens=n, performance_mode="balanced",
                parallel_config=SimpleNamespace(tensor_parallel_size=1))
            vllm_config.VllmConfig._set_cudagraph_sizes(stub)
            assert stub.compilation_config.cudagraph_capture_sizes == dcut.vllm_capture_sizes(seqs, n), (seqs, n)


def test_parse_policy():
    assert dcut.parse_policy("auto") == "auto" and dcut.parse_policy("0.5") == 0.5 and dcut.parse_policy(1) == 1.0
    for bad in ("0", 0, "1.01", "-0.5", "AUTO", "half", None):
        with pytest.raises(ValueError):
            dcut.parse_policy(bad)


# --- the selector, bitwise against the PR's --------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n", [15, 3])
def test_selector_random_logprobs(device, n):
    """bs 1..16, random logprobs (several scales), the auto table of every profiled size."""
    pr, ours = _pair(device, n, 16, costs=_smooth)
    sizes = pr._get_dcut_profile_batch_sizes()
    assert n == 3 or sizes == tuple(range(1, 17))
    generator = torch.Generator().manual_seed(0)
    for bs in range(1, 17):
        for scale in (0.05, 0.5, 3.0):
            logprobs = (-torch.rand((bs, n), generator=generator) * scale).to(device)
            keep, record = _same(pr, ours, logprobs)
            assert record["profile_bs"] == min(x for x in sizes if x >= bs) and not record["fallback"]
            assert int(keep.sum()) == ours.host_keep_counts[bs][int(record["chosen"])]


@pytest.mark.parametrize("device", DEVICES)
def test_selector_ties_and_tiny_logprobs(device):
    """Equal cumulative logprobs (the unstable sort's order decides, as in the PR), values whose exp
    underflows (every score 0: argmax takes the first candidate), and mixtures of both."""
    for n in (15, 3):
        pr, ours = _pair(device, n, 16, costs=_smooth)
        for bs in (1, 2, 5, 16):
            for logprobs in (torch.zeros((bs, n)), torch.full((bs, n), -0.25), torch.full((bs, n), -200.0),
                             torch.full((bs, n), -1e4), torch.tensor([[0.0, -1e-9] * n] * bs)[:, :n],
                             torch.cat([torch.zeros((bs, n // 2)), torch.full((bs, n - n // 2), -150.0)], 1)):
                keep, record = _same(pr, ours, logprobs.to(device))
                if logprobs.min() <= -200 and logprobs.max() <= -200:
                    # exp underflows: every score 0, the first candidate, which keeps 0 drafts when n = 3
                    assert int(record["chosen"]) == 0 and int(keep.sum()) == ours.host_keep_counts[bs][0]


@pytest.mark.parametrize("device", DEVICES)
def test_selector_keep_zero_candidate(device):
    """n = 3: the first candidate keeps 0 drafts (floor((4 bs + 3) / 4) - bs = 0); when it wins every row
    keeps 0 (anchor only)."""
    pr, ours = _pair(device, 3, 8, costs=_smooth)
    assert all(ours.host_keep_counts[bs][0] == 0 for bs in range(1, 9))
    keep, record = _same(pr, ours, torch.full((5, 3), -300.0, device=device))
    assert int(record["chosen"]) == 0 and keep.tolist() == [0] * 5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("chosen", [0, 1, 2, 3])
def test_selector_each_candidate_wins(device, chosen):
    """A table where candidate ``chosen`` is the only cheap one: it is selected (its score is positive)."""
    n, max_bs = 15, 16
    counts = dcut.keep_counts(max_bs, n, "cpu").tolist()

    def costs(bs, target_tokens):
        return 1.0 if target_tokens == bs + counts[bs][chosen] else 1e6
    pr, ours = _pair(device, n, max_bs, costs=costs)
    generator = torch.Generator().manual_seed(chosen)
    for bs in (1, 3, 8, 16):
        keep, record = _same(pr, ours, (-torch.rand((bs, n), generator=generator)).to(device))
        assert int(record["chosen"]) == chosen and int(keep.sum()) == counts[bs][chosen]


@pytest.mark.parametrize("device", DEVICES)
def test_selector_profiled_size_above(device):
    """Profiled sizes {2, 4, 8} (capture sizes 32, 64 and max_bs 8): bs 3 reads 4's costs, bs 5 reads 8's,
    with its own keep counts."""
    n = 15
    pr, ours = _pair(device, n, 8, costs=_smooth, capture_sizes=[32, 64, 100])
    assert sorted(ours.costs_by_bs) == sorted(pr._dcut_costs_by_bs) == [2, 4, 8]
    generator = torch.Generator().manual_seed(4)
    for bs, profiled in ((1, 2), (3, 4), (5, 8), (8, 8)):
        _, record = _same(pr, ours, (-torch.rand((bs, n), generator=generator)).to(device))
        assert record["profile_bs"] == profiled


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("policy", ["auto", 0.25, 0.5, 0.75, 1.0])
def test_selector_fallback_branch(device, policy):
    """No cost row at or above bs: auto falls back to 3/4, a fixed ratio is its own; the top-K over the
    flattened cumulative logprobs, counted per row."""
    n = 15
    pr, ours = _pair(device, n, 8, policy=policy, costs=None)
    generator = torch.Generator().manual_seed(1)
    for bs in (1, 4, 8, 12):
        keep, record = _same(pr, ours, (-torch.rand((bs, n), generator=generator) * 2).to(device))
        ratio = 0.75 if policy == "auto" else policy
        assert record["fallback"] and int(keep.sum()) == dcut.keep_count(bs, n, ratio)
    # auto with a table but bs above every profiled size (bs > max_bs): the fallback too
    pr, ours = _pair(device, n, 4, costs=_smooth)
    keep, record = _same(pr, ours, (-torch.rand((6, n), generator=generator)).to(device))
    assert record["fallback"] and int(keep.sum()) == dcut.keep_count(6, n, 0.75)


@pytest.mark.parametrize("device", DEVICES)
def test_step_logprobs_and_record(device):
    """From the drafter's logits: the PR's greedy logprob path (bf16 logits, float32 logprobs), the live
    rows only, one host record whose fields agree with the device selection."""
    n, vocab, max_bs = 15, 50, 16
    pr, ours = _pair(device, n, max_bs, costs=_smooth)
    generator = torch.Generator().manual_seed(7)
    for rows, live in ((16, list(range(16))), (16, [0, 3, 4, 9, 15]), (5, [2]), (16, [])):
        logits = (torch.randn((rows, n, vocab), generator=generator) * 3).to(device, torch.bfloat16)
        drafted = logits.argmax(-1)
        if not live:
            continue
        index = torch.tensor(live, device=device)
        theirs = pr._select_dcut_keep_lens(pr.token_logprobs(logits.index_select(0, index).reshape(-1, vocab),
                                                             drafted.index_select(0, index).reshape(-1)))
        record = ours.step(logits, drafted, live)
        assert record["keep"] == theirs.tolist() and record["keep_total"] == int(theirs.sum())
        assert record["bs"] == len(live) and record["profile_bs"] == len(live)
        scores = record["candidate_scores"]
        assert record["chosen"] == max(range(4), key=lambda c: (scores[c] / record["candidate_costs_ms"][c], -c))
        assert record["candidates"] == ours.host_keep_counts[len(live)]
        assert record["keep_total"] == record["candidates"][record["chosen"]]
        assert record["predicted_accepted"] == scores[record["chosen"]]
        assert record["select_s"] > 0 and (record["select_gpu_ms"] is None) == (device == "cpu")
    assert torch.equal(dcut.token_logprobs(logits.reshape(-1, vocab), drafted.reshape(-1)),
                       pr.token_logprobs(logits.reshape(-1, vocab), drafted.reshape(-1)).flatten())
    fallback = dcut.Selector(0.5, n, device).step(logits, drafted, list(range(rows)))
    assert fallback["fallback"] and fallback["chosen"] is None and fallback["ratio"] == 0.5
    assert fallback["keep_total"] == dcut.keep_count(rows, n, 0.5) and fallback["predicted_accepted"] > 0


# --- the engine: --mode dcut on the packed verify ----------------------------------------------------

class ConfidentDraft(ScriptedDraft):
    """ScriptedDraft whose drafted token has logit ``confidence(row, start, j)`` (every other token -1): the
    drafter's log-probabilities, and so D-cut's cut, set per row and position."""

    def __init__(self, base, prompt_lengths, script, confidence):
        super().__init__(base, prompt_lengths, script)
        self.confidence = confidence

    def compute_logits(self, hidden, head):
        logits = super().compute_logits(hidden, head)
        tokens = logits.argmax(-1)
        for row, start in enumerate(self.starts):
            for j in range(logits.shape[1]):
                logits[row, j, tokens[row, j]] = self.confidence(row, start, j)
        return logits


def _varied(row, start, j):
    """Confidences that differ by row, position and step, all above -1 (the scripted token stays argmax)."""
    return (0.4, 3.0, 9.0)[(row + start + 2 * j) % 3]


def _dcut_setup(kind="qwen3.5", natural=False, cap=30, confidence=_varied):
    target = _make_target(kind)
    lengths = NATURAL_LENGTHS if natural else PROMPT_LENGTHS
    prompts = _prompts(lengths, NATURAL_SEED if natural else 3)
    reference = BatchEngine(target, None, eos_ids=[EOS]).run_batch(prompts, cap, 1, natural_eos=natural)["tokens"]
    draft = ConfidentDraft(_draft(False), lengths, _independent(reference), confidence)
    return target, draft, prompts, reference


def _packed(target, draft, **kwargs):
    return OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=0, pack_from_first_layer=True, **kwargs)


def _table(max_bs, n, cost=lambda bs, t: 10.0 + t):
    counts = dcut.keep_counts(max_bs, n, "cpu").tolist()
    return {bs: [cost(bs, bs + k) for k in counts[bs]] for bs in range(1, max_bs + 1)}


@pytest.mark.parametrize("kind", KINDS)
def test_fixed_ratio_one_is_the_split_control(kind):
    """(i) A fixed ratio of 1.0 keeps every draft: tokens, kept, KV, GDN state and features after every step
    are bitwise the full-width packed control (dflash-split), finished rows at q inputs in both."""
    target, draft, prompts, reference = _dcut_setup(kind)
    block = 6
    engine = _packed(target, draft)
    runs = {}
    for name, options in (("split", dict(verify="split")),
                          ("dcut", dict(verify="split", dcut=dcut.Selector(1.0, block - 1, "cpu"), finished_width=block))):
        engine.observer = _Snapshots()
        runs[name] = engine.run_batch(prompts, 30, block, **options), engine.observer.steps
    (split, split_steps), (cut, cut_steps) = runs["split"], runs["dcut"]
    assert cut["tokens"] == split["tokens"] == reference and cut["kept"] == split["kept"]
    _assert_bitwise(cut_steps, split_steps, f"{kind} dcut 1.0")
    assert [s["verify_widths"] for s in cut["steps"]] == [s["verify_widths"] for s in split["steps"]]
    assert all(k == block - 1 for s in cut["steps"] for k in s["dcut_keep_lens"] if k is not None)
    assert any(None in s["dcut_keep_lens"] for s in cut["steps"])  # rows end at the cap at different steps
    assert cut["dcut"]["policy"] == 1.0 and cut["dcut"]["fallback_steps"] == len(cut["steps"])


def test_keep_zero_row_commits_one_token():
    """(ii) Row 1's drafts are unsure (logit 0 against -1: about -1.27 each), rows 0 and 2 sure: a fixed ratio
    keeping 2 x 5 drafts of 3 rows gives row 1 none. It verifies the anchor only, commits one token and
    advances by one; the run stays the AR output."""
    confidence = lambda row, start, j: 0.0 if row == 1 else 12.0  # noqa: E731
    target, draft, prompts, reference = _dcut_setup("qwen3.5", confidence=confidence)
    block, b = 6, len(prompts)
    assert dcut.keep_count(b, block - 1, 0.7) == 2 * (block - 1)
    engine = _packed(target, draft)
    result = engine.run_batch(prompts, 30, block, verify="split", dcut=dcut.Selector(0.7, block - 1, "cpu"))
    first, second = result["steps"][:2]
    assert first["dcut_keep_lens"] == [5, 0, 5] and first["verify_widths"] == [6, 1, 6]
    assert first["committed"][1] == first["kept"][1] == 1 and first["accepted"][1] == 0
    assert first["raw_acceptance"][1] == 0 and first["dcut_cut_limited_rows"] >= 1
    assert second["target_logical_lengths"][1] == first["target_logical_lengths"][1] + 1
    assert result["tokens"] == reference and result["finished_row_width"] == 1


@pytest.mark.parametrize("kind", KINDS)
def test_finished_rows_leave_the_selection(kind):
    """(iii) Natural EOS: the selection sees the live rows only (bs = |U|), a finished row has no keep
    length and one input; every layer's MLP sees the packed tokens, MoE expert calls follow the dispatch
    rule. (iv) After every step of mixed widths the KV, GDN recurrent/conv state and next features are the
    full-width engine's (fp32 tolerance), finished rows frozen as there. A cut below the acceptance commits
    fewer tokens than full width would, so the full-width reference replays the cuts: its drafter gets
    every draft past the recorded keep wrong, and both runs commit the same tokens at every step. Tolerance
    5e-5: the row widths differ between the runs, so fp32 sums run in another order."""
    target, draft, prompts, reference = _dcut_setup(kind, natural=True)
    block, cap, layers = 6, 30, target.config.num_hidden_layers
    if kind == "qwen3.5-moe":
        fastpath.install(target)
        fastpath.set_max_dense_pairs(30)  # top-2: prefills grouped, narrow steps small, wide ones fused
    selector = dcut.Selector("auto", block - 1, "cpu", max_bs=len(prompts), costs_by_bs=_table(len(prompts), block - 1))
    seen, cuts, step = [], {}, selector.step

    def spy(logits, drafted, live):
        seen.append(list(live))
        record = step(logits, drafted, live)
        cuts.update(((row, draft.starts[row]), keep) for row, keep in zip(live, record["keep"]))
        return record
    selector.step = spy
    engine = _packed(target, draft)
    engine.observer = _Snapshots()
    fastpath.counters.clear()
    calls, remove = _mlp_tokens(target)
    try:
        result = engine.run_batch(prompts, cap, block, natural_eos=True, verify="split", dcut=selector, budget=24,
                                  finished_width=1)
    finally:
        remove()
    if engine.moe_layers:
        batch_sweep.check_moe_dispatch((engine.moe_layers, engine.top_k), [len(p) for p in prompts],
                                       [s["moe_expected_calls"] for s in result["steps"]], fastpath.counters, kind)
    assert result["tokens"] == reference
    steps = result["steps"]
    assert _decode_calls(calls, prompts, layers) == [[s["packed_input_tokens"]] * layers for s in steps]
    assert any(0 < sum(s["active_rows"]) < len(prompts) for s in steps)
    for s, live in zip(steps, seen):
        assert live == [r for r, a in enumerate(s["active_rows"]) if a] and s["dcut_bs"] == len(live)
        assert [k is None for k in s["dcut_keep_lens"]] == [not a for a in s["active_rows"]]
        assert s["verify_widths"] == [k + 1 if k is not None else 1 for k in s["dcut_keep_lens"]]
        assert s["finished_row_input_tokens"] == len(prompts) - len(live)
        assert s["packed_input_tokens"] == sum(s["verify_widths"]) == s["dcut_keep_total"] + len(prompts)
        assert s["dcut_profile_bs"] == len(live) and not s["dcut_fallback"]
    widths = {w for s in steps for w, a in zip(s["verify_widths"], s["active_rows"]) if a}
    assert len(widths) > 2  # mixed widths
    assert sum(s["dcut_cut_limited_rows"] for s in steps) > 0  # some cuts change the trajectory

    script = draft.script

    def replayed(row, start, count):
        keep = cuts.get((row, start), count)
        return [(t + 1) % EOS if j >= keep else t for j, t in enumerate(script(row, start, count))]
    full = BatchEngine(target, ConfidentDraft(_draft(False), NATURAL_LENGTHS, replayed, _varied), eos_ids=[EOS])
    full.observer = _Snapshots()
    control = full.run_batch(prompts, cap, block, natural_eos=True)
    assert control["tokens"] == reference
    assert [s["committed"] for s in control["steps"]] == [s["committed"] for s in steps]
    assert len(engine.observer.steps) == len(full.observer.steps)
    for t, (mine, theirs) in enumerate(zip(engine.observer.steps, full.observer.steps)):
        assert mine.keys() == theirs.keys()
        for key in theirs:
            for a, b in zip(mine[key], theirs[key]):
                torch.testing.assert_close(a, b, atol=5e-5, rtol=1e-5,
                                           msg=lambda m, t=t, key=key: f"{kind} step {t} {key}: {m}")


def test_dcut_refuses_other_paths():
    target, draft, prompts, _ = _dcut_setup("qwen3", cap=8)
    selector = dcut.Selector(0.5, 5, "cpu")
    layer_cut = OracleBatchEngine(target, draft, eos_ids=[EOS], exit_layer=2)
    for engine, options in ((layer_cut, dict(verify="split")), (_packed(target, draft), dict(verify="full")),
                            (_packed(target, draft), dict(verify="split", teacher="cutoff"))):
        with pytest.raises(ValueError, match="D-cut"):
            engine.run_batch(prompts, 8, 6, dcut=selector, **options)
    with pytest.raises(ValueError, match="drafts per row"):
        _packed(target, draft).run_batch(prompts, 8, 4, verify="split", dcut=selector)


# --- the cost table ------------------------------------------------------------------------------------

def _wide_draft(window):
    """test_batch_engine's sliding drafter with another window."""
    from test_batch_engine import COMMON, MASK
    from transformers import Qwen3Config
    from dflash.model import DFlashDraftModel
    torch.manual_seed(2)
    config = Qwen3Config(num_hidden_layers=2, layer_types=["full_attention", "sliding_attention"],
                         use_sliding_window=True, sliding_window=window, **COMMON)
    config.num_target_layers = 4
    config.dflash_config = {"target_layer_ids": [0, 2], "mask_token_id": MASK, "block_size": 4}
    return DFlashDraftModel(config).eval().float()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("window,seq_len", [(None, 24), (8, 24), (300, 24)])
def test_cost_table_profiles_the_decode_path(kind, window, seq_len):
    """(vi) Block 4 (n = 3) and max_bs 4: the PR's sizes {1, 2, 4}, its four candidates per size (the first
    keeps 0 drafts), T = bs + keep split by divmod over the rows; each dummy step is the drafter on
    [bs, q] and the target's decoder stack (packed from layer 0: every layer sees T tokens) without the
    head, after one random-prompt prefill per row; warmups + timed steps per entry. Nothing it leaves
    behind changes a later run. A sliding drafter whose window (300) exceeds the profile context's paged
    capacity (256), as the 35B's 4096 does 2048's (2304), keeps the context in its window like a run's
    cache: a seq_len-sized draft cache made every dummy step a prompt-sized context."""
    target = _make_target(kind)
    draft = _draft(False) if window is None else _draft(True) if window == 8 else _wide_draft(window)
    engine = _packed(target, draft)
    block, max_bs, warmups, timed = 4, 4, 1, 2
    calls, remove = _mlp_tokens(target)
    heads, noise = [], []
    hooks = [target.lm_head.register_forward_hook(lambda *_: heads.append(1)),
             draft.register_forward_pre_hook(lambda module, args, kwargs: noise.append(
                 tuple(kwargs["noise_embedding"].shape[:2])), with_kwargs=True)]
    try:
        table = dcut.profile_cost_table(engine, max_bs, block_size=block, seed=1, seq_len=seq_len, warmups=warmups,
                                        steps=timed)
    finally:
        remove()
        for hook in hooks:
            hook.remove()
    sizes = [1, 2, 4]
    counts = dcut.keep_counts(max_bs, block - 1, "cpu").tolist()
    assert table["batch_sizes"] == sizes and sorted(table["costs_by_bs"]) == sizes
    assert table["execution"] == "eager packed" and table["seq_len"] == seq_len and not table["with_logits"]
    assert all(c > 0 for costs in table["costs_by_bs"].values() for c in costs)
    entries = iter(table["entries"])
    expected_noise, expected_calls = [], []
    layers = target.config.num_hidden_layers
    for bs in sizes:
        expected_noise.append((bs, block))  # the prefill's first draft
        expected_calls += [seq_len] * layers * bs
        for k, keep in enumerate(counts[bs]):
            e = next(entries)
            per, extra = divmod(bs + keep, bs)
            assert (e["bs"], e["ratio_num"], e["keep"], e["target_tokens"]) == (bs, k + 1, keep, bs + keep)
            assert e["widths"] == [per + (i < extra) for i in range(bs)] and e["physical"] == bs + keep
            expected_noise += [(bs, block)] * (warmups + timed)
            expected_calls += [bs + keep] * layers * (warmups + timed)
    assert counts[1][0] == 0 and noise == expected_noise
    assert [tokens for _, tokens in calls] == expected_calls
    assert len(heads) == sum(sizes)  # the prefills' last-token logits only: no head in a dummy step
    if window == 300:
        return  # a run needs a cache of two such windows (8k prompts: 12k against 2 x 4096); these are 39
    # The engine runs as if the table had never been built.
    prompts = _prompts(PROMPT_LENGTHS, 3)
    fresh = _packed(target, draft).run_batch(prompts, 12, block, verify="split", dcut=dcut.Selector(0.5, 3, "cpu"))
    after = engine.run_batch(prompts, 12, block, verify="split", dcut=dcut.Selector(0.5, 3, "cpu"))
    assert after["tokens"] == fresh["tokens"] and after["kept"] == fresh["kept"]


def test_cost_table_with_logits_adds_the_heads():
    """The preflight variant (not the PR's definition): the target head on the packed tokens and the
    drafter's compute_logits, every dummy step."""
    target, draft = _make_target("qwen3.5"), _draft(False)
    engine = _packed(target, draft)
    heads = []
    hook = target.lm_head.register_forward_hook(lambda *_: heads.append(1))
    try:
        table = dcut.profile_cost_table(engine, 2, block_size=4, seq_len=16, warmups=1, steps=1, with_logits=True)
    finally:
        hook.remove()
    steps = sum(len(c) for c in table["costs_by_bs"].values()) * 2
    assert table["with_logits"] and len(heads) == sum(table["batch_sizes"]) + 2 * steps


def test_cost_table_refuses_other_engines():
    target, draft = _make_target("qwen3"), _draft(False)
    with pytest.raises(ValueError, match="packed"):
        dcut.profile_cost_table(OracleBatchEngine(target, draft, exit_layer=2), 2, block_size=4, seq_len=8)


# --- AR and every engine: commit_s, the steady slice ------------------------------------------------

@pytest.mark.parametrize("kind", ["qwen3", "qwen3.5"])
def test_commit_s_is_monotonic(kind):
    """Every engine records commit_s on the decode clock: after the prefill, non-decreasing, within e2e_s;
    oracle runs (teacher excluded) and graph-free runs alike; raw_acceptance on the DFlash baseline too."""
    target, draft, prompts, reference = _dcut_setup(kind, natural=True)
    runs = [BatchEngine(target, None, eos_ids=[EOS]).run_batch(prompts, 30, 1, natural_eos=True),
            BatchEngine(target, draft, eos_ids=[EOS]).run_batch(prompts, 30, 6, natural_eos=True),
            _packed(target, draft).run_batch(prompts, 30, 6, natural_eos=True, verify="split", teacher="cutoff",
                                             finished_width=1),
            _packed(target, draft).run_batch(prompts, 30, 6, natural_eos=True, verify="split",
                                             dcut=dcut.Selector(0.6, 5, "cpu"))]
    for result in runs:
        assert result["tokens"] == reference
        commits = [s["commit_s"] for s in result["steps"]]
        assert commits[0] >= result["prefill_s"] and commits == sorted(commits) and commits[-1] <= result["e2e_s"]
        steady = batch_sweep.steady_metrics([result])
        assert steady["steady_decode_s"] is None or 0 < steady["steady_decode_s"] <= result["decode_s"]
    assert "raw_acceptance" not in runs[0]["steps"][0] and runs[0]["ar_moe_path"] is None
    assert all(len(s["raw_acceptance"]) == len(prompts) for r in runs[1:] for s in r["steps"])
    assert "wall_commit_s" not in runs[1]["steps"][0]
    assert all(s["wall_commit_s"] >= s["commit_s"] for s in runs[2]["steps"])


def _group(live, batch, commits, prefill=1.0, wall=None):
    """A synthetic group: ``live[t]`` rows live at step t (rows 0..live-1), 2 tokens each, raw acceptance 1."""
    steps = []
    for t, count in enumerate(live):
        rows = [r < count for r in range(batch)]
        step = dict(active_rows=rows, committed=[2 * a for a in rows], raw_acceptance=[1 if a else None for a in rows],
                    commit_s=commits[t])
        if wall is not None:
            step["wall_commit_s"] = wall[t]
        steps.append(step)
    return dict(tokens=[[0]] * batch, prefill_s=prefill, steps=steps)


def test_steady_metrics_definition():
    """The steady slice is the longest prefix of steps starting with all B rows live, per group, pooled; its
    time runs from the end of prefill to the slice's last commit_s; a group whose first step already
    lacks a row has an empty slice (counted)."""
    groups = [_group([4, 4, 4, 3, 1], 4, [1.5, 2.0, 2.5, 3.0, 3.5]),
              _group([4, 2, 4], 4, [1.2, 1.4, 1.6], prefill=0.5),  # live counts never rise; a slice ends at its first drop
              _group([3, 3], 4, [2.0, 3.0])]
    out = batch_sweep.steady_metrics(groups)
    assert out["steady_steps"] == 3 + 1 and out["steady_empty_groups"] == 1 and out["steady_fraction"] == 4 / 10
    assert out["steady_committed_tokens"] == 4 * 8
    assert out["steady_decode_s"] == pytest.approx((2.5 - 1.0) + (1.2 - 0.5))
    assert out["steady_decode_tok_s"] == pytest.approx(32 / 2.2) and out["steady_step_ms"] == pytest.approx(550)
    assert out["steady_tau"] == 2.0 and out["wall_steady_decode_s"] is None and out["steady_keep_ratio"] is None
    walled = batch_sweep.steady_metrics([_group([2, 2, 1], 2, [2.0, 3.0, 4.0], wall=[2.5, 4.0, 5.0])])
    assert walled["wall_steady_decode_s"] == 3.0 and walled["steady_decode_s"] == 2.0
    assert batch_sweep.steady_metrics([dict(tokens=[[0]], prefill_s=1.0, steps=[dict(active_rows=[True],
                                                                                   committed=[1])])])["steady_steps"] is None
    keep = _group([2, 2], 2, [2.0, 3.0])
    for s, lens in zip(keep["steps"], ([3, 0], [1, 1])):
        s.update(dcut_keep_lens=lens, dcut_num_draft_tokens=3)
    assert batch_sweep.steady_metrics([keep])["steady_keep_ratio"] == (4 + 1 + 2 + 2) / 16


# --- the sweep: plans, refusals, summary ----------------------------------------------------------------

def test_dcut_plan(capsys):
    plan = _plan(capsys, "--mode", "dcut")
    e = plan["experiment"]
    assert e["mode"] == "dcut" and e["batch_size"] == 16 and e["documents"] == 32 and e["token_budget"] == 144
    assert {v["exit_layer"] for v in e["layers"].values()} == {0} and e["finished_row_width"] == 1
    assert e["measurement_kind"] == "dcut_auto_performance" and not e["acquisition_excluded"]
    d = e["dcut"]
    assert d["policy"] == "auto" and d["pr_commit"] == "1d2f1f560892e97124a51b0d2efa400fafdec257"
    assert (d["fallback_ratio"], d["ratio_nums"], d["num_draft_tokens"], d["max_bs"]) == (0.75, [1, 2, 3, 4], 15, 16)
    assert (d["profile"]["seq_len"], d["profile"]["warmups"], d["profile"]["steps"]) == (2048, 3, 5)
    assert d["profile"]["batch_sizes"] == list(range(1, 17))
    fixed = _plan(capsys, "--mode", "dcut", "--dcut", "0.5")["experiment"]
    assert fixed["dcut"]["policy"] == 0.5 and fixed["dcut"]["profile"] is None
    assert fixed["measurement_kind"] == "dcut_fixed_performance"
    graphs = _plan(capsys, "--mode", "dcut", "--verify-graphs", "auto")["verify_graphs"]
    assert graphs["models"] == {"qwen3-8b": True, "qwen3.5-9b": True, "qwen3.5-35b-a3b": True, "gemma-4-26b-a4b": False}


def test_ar_plan(capsys):
    """AR graphs where the [B, 1] step can be captured: the 35B's B-token expert calls take the small path
    at the default threshold (eager, noted) unless --ar-moe-path fused, which the plan records."""
    plan = _plan(capsys, "--mode", "ar", "--batch-size", "16", "--documents", "32", "--verify-graphs", "auto")
    graphs = plan["verify_graphs"]
    assert graphs["ar_models"] == {"qwen3-8b": True, "qwen3.5-9b": True, "qwen3.5-35b-a3b": False,
                                   "gemma-4-26b-a4b": False}
    assert "small path" in graphs["notes"]["qwen3.5-35b-a3b"] and "ar_moe_path" not in plan
    assert "ar_override" not in plan["moe_dispatch"]
    assert not batch_sweep.verify_graphs_for(plan, "qwen3.5-35b-a3b", "ar")
    assert batch_sweep.verify_graphs_for(plan, "qwen3.5-9b", "ar")
    fused = _plan(capsys, "--mode", "ar", "--batch-size", "16", "--documents", "32", "--verify-graphs", "auto",
                  "--ar-moe-path", "fused")
    assert fused["verify_graphs"]["ar_models"]["qwen3.5-35b-a3b"] and fused["verify_graphs"]["notes"] == {}
    assert fused["ar_moe_path"] == "fused" and fused["moe_dispatch"]["ar_override"] == "fused"
    on = _plan(capsys, "--mode", "ar", "--batch-size", "16", "--verify-graphs", "on", "--ar-moe-path", "fused",
               "--models", "qwen3.5-35b-a3b")
    assert on["verify_graphs"]["ar_models"] == {"qwen3.5-35b-a3b": True}


def test_ar_dir_is_not_identity(tmp_path, monkeypatch, capsys):
    first = ["--mode", "dcut"]
    assert _resume(tmp_path, monkeypatch, capsys, first, first + ["--ar-dir", str(tmp_path)])[0] == "launched"
    outcome, err = _resume(tmp_path, monkeypatch, capsys, first, ["--mode", "dcut", "--dcut", "0.5"])
    assert outcome == "refused" and "experiment" in err


def test_graph_execution_check_and_exit_code():
    """A planned graph path that failed or stayed eager is a condition failure; the worker's exit flag
    stays a bool (the 2026-10-18 source reused it for the capture failures: int({}) raised TypeError)."""
    ok = dict(verify_execution=dict(capture_failures={}, steps=dict(replay=3, captured=1, eager=0)))
    batch_sweep.check_graph_execution(ok, True)
    batch_sweep.check_graph_execution({}, True)
    eager = dict(verify_execution=dict(capture_failures={}, steps=dict(replay=0, captured=0, eager=4)))
    batch_sweep.check_graph_execution(eager, False)
    with pytest.raises(RuntimeError, match="eagerly"):
        batch_sweep.check_graph_execution(eager, True)
    with pytest.raises(RuntimeError, match="capture failed"):
        batch_sweep.check_graph_execution(dict(suffix_execution=dict(capture_failures={32: "x"})), True)
    tree = ast.parse(textwrap.dedent(inspect.getsource(batch_sweep.worker)))
    values = [node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
              for target in node.targets if isinstance(target, ast.Name) and target.id == "failures"]
    assert values and all(isinstance(v, ast.Constant) and isinstance(v.value, bool) for v in values)


def _record(seconds, tokens, steps, extra=None, prefill=1.0):
    result = dict(repeat=0, group=0, tokens=tokens, decode_s=seconds, e2e_s=seconds + prefill, prefill_s=prefill,
                  committed_output_tokens=sum(map(len, tokens)),
                  decode_committed_output_tokens=sum(map(len, tokens)) - len(tokens), peak_allocated_bytes=[1024],
                  steps=steps, **(extra or {}))
    return dict(status="complete", prompt_ids=["d0", "d1"], prompt_hashes=["h0", "h1"], results=[result])


def _steps(count, live_until, raw, commits, extra=None):
    out = []
    for t in range(count):
        rows = [True, t < live_until]
        step = dict(active_rows=rows, proposed=[15 * a for a in rows], accepted=[raw * a for a in rows],
                    committed=[(raw + 1) * a for a in rows], kept=[(raw + 1) * a for a in rows],
                    output_lengths=[1, 1], raw_acceptance=[raw if a else None for a in rows], commit_s=commits[t],
                    token_budget=144, token_layer_work=100, full_width_token_layer_work=400,
                    room_from_physical_inputs=10)
        step.update((extra or (lambda t, rows: {}))(t, rows))
        out.append(step)
    return out


def test_summary_dcut_against_baseline_and_ar(tmp_path, capsys):
    """A dcut record against its baseline and an AR record: vs-AR ratios (decode, output, steady), tau and
    its retention, keep ratio, choices by |U|, calibration, cut-limited share, the cost table; an AR run
    with graphs or the MoE override still serves (listed), another MoE threshold does not."""
    from dflash.batch_sweep import summarize, write_json
    model, base_dir, ar_dir, run_dir = "qwen3.5-9b", tmp_path / "base", tmp_path / "ar", tmp_path / "run"
    target = dict(target=dict(dtype="bfloat16", device_map_applied={"a": 0}, fastpath={"experts": "fast"}))
    common = ["--batch-size", "2", "--documents", "2", "--models", model]
    base_plan = _plan(capsys, "--mode", "dflash", *common)
    write_json(base_dir / "plan.json", base_plan)
    write_json(base_dir / model / "manifest_dflash.json", dict(target=target))
    write_json(base_dir / model / "s8192/b2/dflash.json",
               _record(2.0, [[1, 2, 3, 4, 5], [1, 2]], _steps(4, 2, 3, [1.5, 2.0, 2.5, 3.0])))
    ar_plan = _plan(capsys, "--mode", "ar", *common, "--verify-graphs", "auto", "--ar-moe-path", "fused")
    write_json(ar_dir / "plan.json", ar_plan)
    write_json(ar_dir / model / "manifest_ar.json", dict(target=target))
    write_json(ar_dir / model / "s8192/b2/ar.json",
               _record(8.0, [[1, 2, 3, 4, 5], [1, 2]], _steps(4, 1, 0, [3.0, 5.0, 7.0, 9.0])))

    def selected(t, rows):
        keep = [3, 15 if rows[1] else None] if t % 2 else [0, 7 if rows[1] else None]
        return dict(dcut_num_draft_tokens=15, dcut_bs=sum(rows), dcut_profile_bs=sum(rows), dcut_fallback=False,
                    dcut_candidates=[3, 7, 11, 15] if sum(rows) == 1 else [6, 14, 22, 30],
                    dcut_candidate_costs_ms=[1.0, 2.0, 3.0, 4.0], dcut_candidate_scores=[0.5, 1.0, 1.5, 2.0],
                    dcut_chosen=t % 4, dcut_keep_lens=keep, dcut_keep_total=sum(k for k in keep if k is not None),
                    dcut_predicted_accepted=2.0, dcut_cut_limited_rows=1, dcut_select_s=0.001,
                    dcut_select_gpu_ms=0.25)
    table = dict(costs_by_bs={"1": [1.0, 2.0, 3.0, 4.0], "2": [1.5, 2.5, 3.5, 4.5]}, seconds=42.0)
    write_json(run_dir / model / "manifest_dcut.json", dict(target=target))
    write_json(run_dir / model / "s8192/b2/dcut.json",
               _record(1.0, [[1, 2, 3, 4, 5], [1, 2]], _steps(4, 2, 2, [1.25, 1.5, 1.75, 2.0], selected),
                       extra=dict(dcut=dict(policy="auto"), dcut_cost_table=table, wall_decode_s=1.5)))
    plan = _plan(capsys, "--mode", "dcut", *common, "--baseline-dir", str(base_dir), "--ar-dir", str(ar_dir))
    summarize(run_dir, plan)
    row = next(csv.DictReader((run_dir / "summary.csv").open()))
    assert row["baseline_used"] == "True" and row["ar_used"] == "True", (row["baseline_reason"], row["ar_reason"])
    assert row["ar_moe_override"] == "fused" and row["ar_verify_graphs"] == "True"
    # decode tok/s: 5 / 1.0 here, 5 / 8.0 for AR; output tok/s: 7 / 2.0 and 7 / 9.0
    assert float(row["speedup_vs_ar"]) == pytest.approx(8.0) and float(row["output_speedup_vs_ar"]) == pytest.approx(4.5)
    # steady: both rows live for 2 steps here (2 x 2 x 3 tokens by 1.5 - 1.0 s), 1 step for AR (2 x 1 by 3.0 - 1.0 s)
    assert float(row["steady_decode_tok_s"]) == pytest.approx(24) and float(row["ar_steady_decode_tok_s"]) == 1.0
    assert float(row["steady_speedup_vs_ar"]) == pytest.approx(24) and row["ar_output_rows_equal"] == "2/2"
    assert float(row["tau"]) == 3.0 and float(row["baseline_tau"]) == 4.0 and float(row["tau_retention"]) == 0.75
    assert float(row["steady_tau_retention"]) == 0.75
    # live row-steps: keep 0, 7 | 3, 15 | 0 | 3, each +1 for the anchor, over 16 per row-step
    assert float(row["dcut_keep_ratio"]) == pytest.approx((1 + 8 + 4 + 16 + 1 + 4) / (16 * 6))
    assert json.loads(row["dcut_choice_distribution"]) == {"1": [0, 0, 1, 1], "2": [1, 1, 0, 0]}
    assert float(row["dcut_calibration"]) == pytest.approx(8.0 / 12) and float(row["dcut_cut_limited_fraction"]) == 4 / 6
    assert float(row["dcut_select_ms_per_step"]) == pytest.approx(1.0) and float(row["dcut_profile_s"]) == 42.0
    text = (run_dir / "experiment_comparison.md").read_text()
    assert "## D-cut" in text and "92%" in text and "### Cost table: qwen3.5-9b" in text and "T=8: 1.50" in text
    assert "used (graphs on, MoE fused)" in (run_dir / "steady_state.md").read_text()
    # An AR record under another MoE threshold: no ratio, the reason given.
    write_json(ar_dir / "plan.json", dict(ar_plan, moe_dispatch=dict(fastpath.moe_dispatch_policy(512), ar_override="fused")))
    summarize(run_dir, plan)
    row = next(csv.DictReader((run_dir / "summary.csv").open()))
    assert row["ar_used"] == "False" and "moe_dispatch" in row["ar_reason"] and row["speedup_vs_ar"] == ""
    # The baseline run itself takes --ar-dir too (no experiment section).
    write_json(ar_dir / "plan.json", ar_plan)
    summarize(base_dir, _plan(capsys, "--mode", "dflash", *common, "--ar-dir", str(ar_dir)))
    row = next(csv.DictReader((base_dir / "summary.csv").open()))
    assert row["ar_used"] == "True" and float(row["speedup_vs_ar"]) == pytest.approx(4.0)
    assert float(row["steady_steps"]) == 2 and "| dflash |" in (base_dir / "steady_state.md").read_text()


# --- CUDA: graphs ----------------------------------------------------------------------------------------

class _StateSnapshots(_Snapshots):
    """KV and GDN state after every step (an AR step has no draft features)."""

    def memory(self, cache, dc, selected, hidden, transaction, phase="after_rollback"):
        if phase != "after_rollback":
            return
        snap = {}
        for layer, buffers in cache.buffers.items():
            snap[("kv", layer)] = [torch.cat([b[row, :, :n] for b in buffers]) for row, n in enumerate(cache.lengths)]
        for index, layer in enumerate(cache.layers):
            if hasattr(layer, "recurrent_states") and layer.recurrent_states[0] is not None:
                snap[("gdn", index)] = [layer.recurrent_states[0].clone(), layer.conv_states[0].clone()]
        self.steps.append(snap)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
@pytest.mark.parametrize("kind,override", [("qwen3", None), ("qwen3.5", None), ("qwen3.5-moe", None),
                                           ("qwen3.5-moe", "fused")])
@pytest.mark.parametrize("devices", [1, 2])
def test_cuda_ar_graphs_replay_the_eager_step(kind, override, devices):
    """bf16 AR by graphs is bitwise the eager AR: tokens, KV and GDN state after every step (rows that ended
    stay frozen while the others run: the per-row step count from fixed storage), the same kernel
    counters. The first step captures, every later one replays. MoE: the threshold lowered to B x top-2
    (the fused path), or the AR-only fused override at the default threshold."""
    if torch.cuda.device_count() < devices:
        pytest.skip("needs a second GPU")
    target, _ = _cuda_graph_pair(kind, devices)
    prompts = _cuda_prompts()
    cap = 30
    if kind == "qwen3.5-moe" and override is None:
        fastpath.set_max_dense_pairs(len(prompts) * 2)
    # An EOS row 0 reaches early: rows end at different steps.
    eos = BatchEngine(target, None).run_batch(prompts, 6, 1)["tokens"][0][3]
    runs = {}
    for graphs in (False, True):
        fastpath.counters.clear()
        engine = BatchEngine(target, None, eos_ids=[eos], verify_graphs=graphs, ar_moe_path=override)
        engine.observer = _StateSnapshots()
        result = engine.run_batch(prompts, cap, 1, natural_eos=True)
        _target_coverage(engine, result, fastpath.counters)
        runs[graphs] = engine, result, dict(fastpath.counters)
    (eager, plain, plain_counters), (engine, graphed, counters) = runs[False], runs[True]
    steps = len(graphed["steps"])
    assert any(0 < sum(s["active_rows"]) < len(prompts) for s in graphed["steps"])
    assert graphed["tokens"] == plain["tokens"] and graphed["kept"] == plain["kept"]
    _assert_bitwise(engine.observer.steps, eager.observer.steps, f"{kind} AR graphs")
    assert counters == plain_counters
    assert graphed["verify_execution"]["steps"] == dict(replay=steps - 1, captured=1, eager=0)
    assert graphed["verify_execution"]["capture_failures"] == {} and len(engine.rect.segments) == devices
    assert graphed["decode_s"] < graphed["wall_decode_s"] and graphed["ar_moe_path"] == override
    assert all(s["wall_commit_s"] > s["commit_s"] for s in graphed["steps"])
    batch_sweep.check_graph_execution(graphed, True)
    if kind == "qwen3.5-moe":
        # Every decode step's B-token expert calls fused (the threshold or the override); the prefills at
        # the threshold itself: fused at 8 pairs, small at the default (the override is AR decode only).
        from dflash.oracle import moe_calls, moe_layout
        layout = moe_layout(target, engine.config)
        with fastpath.forced_moe_path(override):
            decode = [moe_calls([(len(prompts), layout[0])], layout[1])] * steps
        assert decode[0]["fused"] == layout[0]
        found = batch_sweep.check_moe_dispatch(layout, [len(p) for p in prompts], decode, counters, kind)
        assert found["observed"]["small"] == (0 if override is None else len(prompts) * layout[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
def test_cuda_ar_small_expert_path_stays_eager():
    """At the default threshold the 4-row AR step's expert calls take the small path: the runner leaves the
    step eager and a planned graph run fails the sweep's check."""
    target, _ = _cuda_graph_pair("qwen3.5-moe", 1)
    result = BatchEngine(target, None, eos_ids=[EOS], verify_graphs=True).run_batch(_cuda_prompts(), 8, 1)
    assert result["verify_execution"]["steps"]["eager"] == len(result["steps"])
    with pytest.raises(RuntimeError, match="eagerly"):
        batch_sweep.check_graph_execution(result, True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("devices", [1, 2])
def test_cuda_dcut_graphs_replay_the_static_path(kind, devices):
    """(v) bf16 D-cut (auto, the table profiled on the graph path) by graphs is bitwise the same static path
    eagerly: tokens, keep lengths, KV, GDN state, features. The table: static graphs, one physical count
    per entry, the runner's padded count of T."""
    if torch.cuda.device_count() < devices:
        pytest.skip("needs a second GPU")
    target, draft = _cuda_graph_pair(kind, devices)
    prompts = _cuda_prompts()
    block, cap, b = 6, 40, len(prompts)
    if kind == "qwen3.5-moe":
        fastpath.set_max_dense_pairs(32)
    profiler = _packed(target, draft, verify_graphs=True)
    table = dcut.profile_cost_table(profiler, b, block_size=block, seq_len=32, warmups=1, steps=2)
    runner = profiler.executor.runner
    assert table["execution"] == "static (graphs)" and table["suffix_runner_delta"]["captures"] > 0
    assert all(e["physical"] == runner.physical(e["target_tokens"]) for e in table["entries"])
    head = target.lm_head.weight.device
    runs = {}
    for graphs in (False, True):
        engine = _packed(target, draft, verify_graphs=True)
        engine.executor.runner.graphs = graphs
        engine.observer = _Snapshots()
        fastpath.counters.clear()
        selector = dcut.Selector("auto", block - 1, head, max_bs=b, costs_by_bs=table["costs_by_bs"])
        result = engine.run_batch(prompts, cap, block, verify="split", dcut=selector, budget=24)
        batch_sweep.check_split_coverage(engine, result, fastpath.counters, draft, [len(p) for p in prompts])
        runs[graphs] = engine, result
    (eager, plain), (engine, graphed) = runs[False], runs[True]
    assert graphed["tokens"] == plain["tokens"] and graphed["kept"] == plain["kept"]
    assert [s["dcut_keep_lens"] for s in graphed["steps"]] == [s["dcut_keep_lens"] for s in plain["steps"]]
    _assert_bitwise(engine.observer.steps, eager.observer.steps, f"{kind} dcut graphs")
    kinds = graphed["suffix_execution"]["steps"]
    assert kinds["eager"] == 0 and graphed["suffix_execution"]["capture_failures"] == {}
    assert all(s["dcut_select_gpu_ms"] > 0 for s in graphed["steps"])
    batch_sweep.check_graph_execution(graphed, True)


# --- the learned policy (agent_reco recommendation 2): drafter survival top-N ------------------------

def _learned(tmp_path, block, cost=None, seed=0):
    import numpy as np
    from dflash import survival
    rng = np.random.default_rng(seed)
    k = len(survival.DRAFTER_FEATURES)
    path = tmp_path / f"drafter_{block}.npz"
    np.savez(path, kind="drafter_survival", block_size=block, lam=100.0, label="hazard",
             feature_names=np.array(survival.DRAFTER_FEATURES), mean=np.zeros(k, np.float32),
             std=np.ones(k, np.float32), beta=np.r_[-1.0, rng.standard_normal(k)], check="{}")
    return dcut.LearnedSurvival(path, cost or dict(a=20.0, b=0.5), "cpu")


def _top_n_reference(surv, committed, fixed, slope):
    """Brute force over N of the global top-N (stable by row-major order); per row, its kept prefix length."""
    flat = sorted(((float(surv[i, j]), i, j) for i in range(surv.shape[0]) for j in range(surv.shape[1])),
                  key=lambda t: -t[0])
    best = max(range(len(flat) + 1),
               key=lambda n: ((committed + sum(t[0] for t in flat[:n])) / (fixed + slope * n), -n))
    kept = {(i, j) for _, i, j in flat[:best]}
    return [next((j for j in range(surv.shape[1]) if (i, j) not in kept), None) for i in range(surv.shape[0])]


def test_learned_selector_is_the_survival_top_n(tmp_path):
    from dflash import draft_stats, survival
    torch.manual_seed(0)
    block, rows, vocab = 16, 7, 40
    learned = _learned(tmp_path, block)
    selector = dcut.Selector("learned", block - 1, "cpu", learned=learned)
    logits = torch.randn(rows, block - 1, vocab) * 2
    drafted = logits.argmax(-1)
    drafted[:, 3::4] = torch.randint(0, vocab, drafted[:, 3::4].shape)  # some unsure drafts
    for live in (list(range(rows)), [0, 2, 3, 6], [5]):
        record = selector.step(logits, drafted, live)
        index = torch.tensor(live)
        stats = draft_stats._reference(logits.index_select(0, index).reshape(-1, vocab),
                                       drafted.index_select(0, index).reshape(-1)).view(len(live), block - 1, 3)
        surv = survival.survival(learned.scores(stats))
        fixed = 20.0 + 0.5 * (len(live) + (rows - len(live)))
        first = _top_n_reference(surv, len(live), fixed, 0.5)
        assert record["keep"] == [block - 1 if j is None else j for j in first]
        assert record["keep_total"] == sum(record["keep"]) and record["bs"] == len(live)
        assert record["chosen"] is None and record["candidates"] is None and not record["fallback"]
        assert record["learned_top_n"] == sum(k if k < block - 1 else block - 2 for k in record["keep"])
        assert record["predicted_accepted"] >= 0
    with pytest.raises(ValueError):
        dcut.Selector("learned", block - 1, "cpu")
    with pytest.raises(ValueError):
        dcut.Selector("learned", 5, "cpu", learned=learned)  # fit on blocks of 16


def test_learned_selector_cuts_more_as_tokens_cost_more(tmp_path):
    torch.manual_seed(1)
    block, rows, vocab = 16, 32, 40
    logits = torch.randn(rows, block - 1, vocab) * 2
    drafted = logits.argmax(-1)
    totals = [dcut.Selector("learned", block - 1, "cpu", learned=_learned(tmp_path, block, dict(a=50.0, b=b)))
              .step(logits, drafted, list(range(rows)))["keep_total"] for b in (0.01, 0.2, 1.0, 10.0)]
    assert totals == sorted(totals, reverse=True) and totals[0] > totals[-1]


def test_learned_policy_is_lossless(tmp_path):
    """The learned keep lengths on the packed verify: the run stays the AR output, the widths vary."""
    target, draft, prompts, reference = _dcut_setup("qwen3.5")
    block = 6
    selector = dcut.Selector("learned", block - 1, "cpu", learned=_learned(tmp_path, block, dict(a=1.0, b=4.0)))
    result = _packed(target, draft).run_batch(prompts, 30, block, verify="split", dcut=selector)
    assert result["tokens"] == reference
    keeps = {k for s in result["steps"] for k in s["dcut_keep_lens"] if k is not None}
    assert len(keeps) > 1
    for s in result["steps"]:
        assert s["verify_widths"] == [k + 1 if k is not None else 1 for k in s["dcut_keep_lens"]]


def test_parse_policy_learned():
    assert dcut.parse_policy("learned") == "learned"
    section = dcut.describe("learned", 15, 32, learned=dict(params="x.npz", cost=dict(a=1.0, b=0.1)))
    assert section["policy"] == "learned" and section["profile"] is None and section["learned"]["cost"]["b"] == 0.1


def test_linear_cost_table_prices_every_size():
    """agent_reco #5: the PR's candidates at a + b * (bs + keep), a row for every bs."""
    table = dcut.linear_cost_table(32, 15, 85.7, 0.19)
    counts = dcut.keep_counts(32, 15, "cpu").tolist()
    assert sorted(table) == list(range(1, 33))
    assert table[32] == pytest.approx([85.7 + 0.19 * (32 + k) for k in counts[32]])
    selector = dcut.Selector("auto", 15, "cpu", max_bs=32, costs_by_bs=table)
    assert selector.candidates(23)[2] == 23  # its own row, not the next profiled size
    with pytest.raises(ValueError):
        dcut.linear_cost_table(32, 15, 0.0, 0.19)
