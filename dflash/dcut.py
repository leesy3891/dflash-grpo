"""D-cut: dynamic draft pruning of vLLM PR #47131, inside the static batch engine.

Reference: https://github.com/vllm-project/vllm/pull/47131 at head
1d2f1f560892e97124a51b0d2efa400fafdec257 (Apache-2.0; ``vllm/v1/spec_decode/dflash.py``
``_sample_draft_tokens``, ``_select_dcut_keep_lens``, ``_get_dcut_keep_count``,
``profile_dcut_cost_table``, ``_get_dcut_profile_batch_sizes``, ``_profile_dcut_full_cost_ms``;
the scheduler's ``_dcut_truncate`` and keep-ratio statistics). The selection runs
the PR's operations in the PR's order, quirks included (no bonus token in the
score, the 3/4 fallback, the unstable sort and top-k, the per-row count by
``scatter_add``, the boolean-mask indexing that syncs the host). What the engine
adds around it is recording: the candidates' scores, the chosen one, the
expected accepted drafts, and the time.

Per step, with ``n`` drafts per row (block 16: anchor + 15) and ``bs`` live rows:

    logprob[b, j] = logits[b, j, draft].float() - logsumexp(logits[b, j]).float()   (bf16 logits)
    cum = logprob.cumsum(1).flatten()
    keep_counts[bs] = clamp(floor((bs * (n + 1) * k + 3) / 4) - bs, min=0), k = 1..4
    auto with a cost row for some profiled size >= bs: the candidate maximising
        (sum of the top keep_counts[c] exp(cum)) / cost[c]; the drafts kept are the
        first keep_counts[c] of the descending sort
    otherwise (fixed ratio r, or auto without a cost row: r = 3/4):
        the top max(0, ceil(bs * (n + 1) * r) - bs) of cum
    keep_lens[row] = kept drafts of the row (a prefix: cum falls along a row)

A row then verifies ``x[0 : 1 + keep_lens[row]]``; the bonus position always stays.

Policy ``learned`` (not the PR; agent_reco recommendation 2, "layer 0 probe"): the
same packed verify, but the kept drafts come from a trained drafter-only hazard
model (queue/probe_cb32/export_drafter_probe.py): per live row the drafter's
log p / entropy / margin of d_1 .. d_{n-1} (``dflash.draft_stats``) give
``dflash.survival.DRAFTER_FEATURES``, a standardized logistic their first-reject
hazard, its cumulative product the survival S_j, and the step keeps the global
top-N of S maximizing ``(bs + sum S) / (a + b * (packed tokens + N))`` with the
step cost a + b * tokens given (not the profiled table, whose intercept misses
the fixed costs). Every N is a candidate; there is no table and no profile.

The cost table (``profile_cost_table``) is the PR's: per profiled batch size and
candidate, one dummy step -- the drafter's forward on ``[bs, n + 1]`` and the
target's backbone forward on ``bs + keep`` packed tokens split evenly over the
rows -- after a ``2048``-token random prompt, 3 warmups and the mean of 5.
"""
from __future__ import annotations

from contextlib import nullcontext
import math
import time

import torch
from transformers import DynamicCache

PR_URL = "https://github.com/vllm-project/vllm/pull/47131"
PR_COMMIT = "1d2f1f560892e97124a51b0d2efa400fafdec257"
PR_DIFF_SHA256 = "b8c11c1765ac8f49d1f1616ac5956ca4e61d0aebccec53265217c00073fe009e"
FALLBACK_RATIO = 3 / 4
RATIO_NUMS = (1, 2, 3, 4)
PROFILE_SEQ_LEN = 2048
PROFILE_WARMUPS = 3
PROFILE_STEPS = 5
# vLLM 0.28 VllmConfig._set_cudagraph_sizes defaults (the PR's profile sizes derive from them).
VLLM_MAX_NUM_BATCHED_TOKENS = 8192
VLLM_DEFAULT_MAX_GRAPH_SIZE = 512  # 1024 on data-center Blackwell only


def keep_count(bs, num_draft_tokens, ratio):
    """``DFlashProposer._get_dcut_keep_count``: drafts kept by a ratio of the target's query tokens."""
    return max(0, math.ceil(bs * (num_draft_tokens + 1) * ratio) - bs)


def keep_counts(max_bs, num_draft_tokens, device):
    """``profile_dcut_cost_table``'s ``_dcut_keep_counts``: [max_bs + 1, 4], row bs, candidate k / 4."""
    bs_range = torch.arange(max_bs + 1, device=device, dtype=torch.long)[:, None]
    ratio_nums = torch.tensor(RATIO_NUMS, device=device, dtype=torch.long)
    counts = torch.div(bs_range * (num_draft_tokens + 1) * ratio_nums + 3, 4, rounding_mode="floor")
    return torch.clamp(counts - bs_range, min=0)


def vllm_capture_sizes(max_num_seqs, num_speculative_tokens, max_num_batched_tokens=VLLM_MAX_NUM_BATCHED_TOKENS,
                       default_max_graph_size=VLLM_DEFAULT_MAX_GRAPH_SIZE):
    """vLLM 0.28's default ``cudagraph_capture_sizes`` (``VllmConfig._set_cudagraph_sizes``: no user sizes,
    no interactivity mode, no sequence parallelism). D-cut forces piecewise graphs, so the spec-decode rounding
    to multiples of ``num_speculative_tokens + 1`` (FULL decode graphs only) does not apply."""
    largest = min(max_num_seqs * (1 + num_speculative_tokens) * 2, default_max_graph_size)
    largest = min(max_num_batched_tokens, largest)
    sizes = [i for i in (1, 2, 4) if i <= largest]
    if largest >= 8:
        sizes += list(range(8, min(largest + 1, 256), 8))
    if largest >= 256:
        sizes += list(range(256, largest + 1, 16))
    if max_num_batched_tokens <= largest and max_num_batched_tokens not in sizes:
        sizes.append(max_num_batched_tokens)
    return sorted(set(sizes))


def profile_batch_sizes(capture_sizes, num_draft_tokens, max_bs):
    """``_get_dcut_profile_batch_sizes``: capture sizes that are whole requests of ``n + 1`` tokens, and max_bs."""
    full = 1 + num_draft_tokens
    sizes = [c // full for c in capture_sizes if c % full == 0 and 0 < c // full <= max_bs]
    sizes.append(max_bs)
    return tuple(sorted(set(sizes)))


def is_prefix(policy):
    return isinstance(policy, str) and policy.startswith("prefix:")


def prefix_width(policy):
    """``prefix:K`` -> K, the fixed verify width of every live row (anchor + K - 1 drafts)."""
    return int(policy.split(":", 1)[1])


def parse_policy(value):
    """The CLI value: ``auto`` (selector), ``learned`` (the drafter survival top-N), ``prefix:K`` (fixed prefix: every
    live row verifies the anchor and its first K - 1 drafts, packed from the first layer; not the PR) or a fixed ratio
    in (0, 1]. 0 (D-cut off) is the plain dflash run."""
    if isinstance(value, str) and value in ("auto", "learned"):
        return value
    if isinstance(value, str) and value.startswith("prefix:"):
        try:
            k = int(value.split(":", 1)[1])
        except ValueError:
            raise ValueError(f"--dcut prefix:K needs an integer K, got {value!r}") from None
        if k < 1:
            raise ValueError(f"--dcut prefix:K needs K >= 1, got {value!r}")
        return f"prefix:{k}"
    try:
        ratio = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"--dcut takes 'auto', 'learned' or a ratio in (0, 1], got {value!r}") from None
    if not 0 < ratio <= 1:
        raise ValueError(f"--dcut ratio must be in (0, 1] (D-cut off is --mode dflash), got {value!r}")
    return ratio


def token_logprobs(logits, draft_ids):
    """``_sample_draft_tokens`` (greedy): the drafted tokens' log-probabilities, [N] float32, from [N, V] logits."""
    return logits.gather(1, draft_ids.unsqueeze(1)).squeeze(1).float() - torch.logsumexp(logits, dim=-1).float()


class LearnedSurvival:
    """The exported drafter-only hazard model (``export_drafter_probe.py``) and the step cost of its top-N."""

    def __init__(self, params, cost, device):
        import numpy as np
        from . import survival
        p = np.load(params, allow_pickle=False)
        if "kind" not in p.files or str(p["kind"]) != "drafter_survival":
            raise ValueError(f"{params}: not a drafter survival export (queue/probe_cb32/export_drafter_probe.py)")
        if tuple(str(x) for x in p["feature_names"]) != survival.DRAFTER_FEATURES:
            raise ValueError(f"{params}: features {list(p['feature_names'])}, the runtime computes "
                             f"{list(survival.DRAFTER_FEATURES)}")
        self.params = str(params)
        self.block_size = int(p["block_size"])
        self.lam = float(p["lam"])
        self.device = torch.device(device)
        f32 = lambda name: torch.tensor(p[name], dtype=torch.float32, device=self.device)  # noqa: E731
        self.mean, self.std = f32("mean"), f32("std")
        beta = torch.tensor(p["beta"], dtype=torch.float32, device=self.device)
        self.bias, self.weights = float(beta[0]), beta[1:]
        self.cost = {k: float(cost[k]) for k in ("a", "b")}
        if not (self.cost["a"] > 0 and self.cost["b"] > 0):
            raise ValueError(f"step cost: need a > 0, b > 0, got {self.cost}")

    def scores(self, draft):
        """[bs, n, 3] drafter log p / entropy / margin of d_1 .. d_n -> [bs, n - 1] hazard logits of rows 1..n-1."""
        from . import survival
        x = survival.drafter_features(draft, self.block_size)
        return self.bias + torch.nan_to_num((x - self.mean) / self.std) @ self.weights

    def describe(self):
        from . import survival
        return dict(params=self.params, block_size=self.block_size, lam=self.lam, cost=self.cost,
                    features=list(survival.DRAFTER_FEATURES), label="hazard: y = [j == tau + 1] on rows j <= tau + 1")


class Selector:
    """The PR's keep-length selection for one engine (one cost table).

    ``policy``: ``'auto'`` (needs ``costs_by_bs``; a size with no profiled size
    above it falls back to 3/4), a fixed ratio (no table: always the
    fallback branch with that ratio), or ``'learned'`` (needs ``learned``, a
    ``LearnedSurvival``: the survival top-N, not the PR's selection).
    ``finished_width``: the inputs of a finished row in the packed verify (the
    learned cost counts them).
    """

    def __init__(self, policy, num_draft_tokens, device, *, max_bs=None, costs_by_bs=None, learned=None,
                 finished_width=1):
        if (policy == "learned") != (learned is not None):
            raise ValueError("the learned policy needs its model (LearnedSurvival), and only it takes one")
        if learned is not None and learned.block_size != num_draft_tokens + 1:
            raise ValueError(f"the drafter survival model was fit on blocks of {learned.block_size}, the selector "
                             f"has {num_draft_tokens} drafts per row")
        self.policy = policy
        self.prefix = prefix_width(policy) if is_prefix(policy) else None
        if self.prefix is not None and not 1 <= self.prefix <= num_draft_tokens + 1:
            raise ValueError(f"prefix:{self.prefix} outside 1 .. {num_draft_tokens + 1}")
        self.learned = learned
        self.finished_width = finished_width
        self.n = num_draft_tokens
        self.device = torch.device(device)
        self.costs_by_bs = {}
        self.host_costs = {}
        self.keep_counts = None
        if policy == "auto":
            if max_bs is None:
                raise ValueError("the selector needs max_bs")
            self.keep_counts = keep_counts(max_bs, num_draft_tokens, self.device)
            for bs, costs in (costs_by_bs or {}).items():
                self.host_costs[bs] = [float(c) for c in costs]
                self.costs_by_bs[bs] = torch.tensor(self.host_costs[bs], dtype=torch.float32, device=self.device)
            self.host_keep_counts = self.keep_counts.tolist()

    def candidates(self, bs):
        """Host view of a size's candidates: (keep counts, costs ms, profiled size) -- None without a cost row."""
        profile_bs = min((x for x in self.costs_by_bs if x >= bs), default=None)
        if profile_bs is None:
            return None, None, None
        return self.host_keep_counts[bs], self.host_costs[profile_bs], profile_bs

    def select(self, logprobs):
        """``_select_dcut_keep_lens`` on [bs, n] float32 logprobs. Returns (keep_lens [bs] int32, record), the
        record's tensors on the device: ``scores`` [4] and ``chosen`` (auto), or ``predicted`` (fallback)."""
        bs, num_draft_tokens = logprobs.shape
        cumlogprobs = logprobs.cumsum(dim=1).flatten()
        profile_bs = min((x for x in self.costs_by_bs if x >= bs), default=None)
        record = dict(profile_bs=profile_bs, fallback=profile_bs is None)
        if profile_bs is None:
            dcut = self.policy
            if dcut == "auto":
                dcut = FALLBACK_RATIO
            num_keep_draft_tokens = keep_count(bs, num_draft_tokens, float(dcut))
            top_values, top_indices = torch.topk(cumlogprobs, k=num_keep_draft_tokens)
            updates = torch.ones_like(top_indices, dtype=torch.int32)
            record.update(ratio=float(dcut), num_keep=num_keep_draft_tokens, predicted=torch.exp(top_values).sum())
        else:
            keep = self.keep_counts[bs]
            costs = self.costs_by_bs[profile_bs]
            sorted_logprobs, top_indices = torch.sort(cumlogprobs, descending=True)
            prefix_scores = torch.cumsum(torch.exp(sorted_logprobs), dim=0)
            candidate_scores = torch.zeros_like(costs)
            valid = keep > 0
            candidate_scores[valid] = prefix_scores[keep[valid] - 1]
            chosen = torch.argmax(candidate_scores / costs)
            num_keep_draft_tokens = keep[chosen]
            updates = (torch.arange(bs * num_draft_tokens, device=self.device)
                       < num_keep_draft_tokens).to(torch.int32)
            record.update(scores=candidate_scores, chosen=chosen)
        keep_lens = torch.zeros((bs,), dtype=torch.int32, device=self.device)
        keep_lens.scatter_add_(0, top_indices // num_draft_tokens, updates)
        return keep_lens, record

    def select_learned(self, draft, rows):
        """The survival top-N over ``draft`` [bs, n, 3] (the live rows' drafter statistics) in a batch of ``rows``
        physical rows. Returns (keep_lens [bs] int32, N* (0-d), sum of S kept (0-d)), on the device."""
        from . import survival
        bs = draft.shape[0]
        cost = self.learned.cost
        surv = survival.survival(self.learned.scores(draft))
        fixed = cost["a"] + cost["b"] * (bs + (rows - bs) * self.finished_width)
        widths, keep, gain = survival.top_n(surv, bs, fixed, cost["b"], self.n + 1)
        return (widths - 1).to(torch.int32), keep, gain

    def step(self, logits, draft_ids, live):
        """One decode step's selection over the live rows ``live`` (row indices) of the drafter's [B, n, V]
        logits and [B, n] drafted ids, both on the selector's device. One host copy: the keep lengths with
        the record. Returns the host record; ``select_s`` is its host time (it waits for the drafter's
        kernels too: no sync before it), ``select_gpu_ms`` the selection's kernels between CUDA events."""
        started = time.perf_counter()
        rows = logits.shape[0]
        cuda = self.device.type == "cuda"
        if cuda:
            events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            events[0].record(torch.cuda.current_stream(self.device))
        bs, vocab = len(live), logits.shape[-1]
        if self.prefix is not None:
            keep_list = [self.prefix - 1] * bs
            return dict(bs=bs, profile_bs=None, fallback=False, keep=keep_list, keep_total=sum(keep_list),
                        candidates=None, candidate_costs_ms=None, candidate_scores=None, chosen=None, ratio=None,
                        predicted_accepted=None, prefix=self.prefix, select_s=time.perf_counter() - started,
                        select_gpu_ms=None)
        if bs != logits.shape[0]:
            # Through pinned memory: a pageable copy would wait for the drafter here.
            index = torch.tensor(live, dtype=torch.long)
            index = index.pin_memory().to(logits.device, non_blocking=True) if cuda else index
            logits, draft_ids = logits.index_select(0, index), draft_ids.index_select(0, index)
        if self.policy == "learned":
            from . import draft_stats
            draft = draft_stats.stats(logits.reshape(-1, vocab), draft_ids.reshape(-1)).view(bs, self.n, 3)
            keep_lens, keep, gain = self.select_learned(draft, rows)
            if cuda:
                events[1].record(torch.cuda.current_stream(self.device))
            host = torch.cat([keep_lens.float(), keep.float().view(1), gain.float().view(1)]).tolist()
            keep_list = [int(k) for k in host[:bs]]
            out = dict(bs=bs, profile_bs=None, fallback=False, keep=keep_list, keep_total=sum(keep_list),
                       candidates=None, candidate_costs_ms=None, candidate_scores=None, chosen=None, ratio=None,
                       predicted_accepted=host[bs + 1], learned_top_n=int(host[bs]))
            out["select_s"] = time.perf_counter() - started
            out["select_gpu_ms"] = events[0].elapsed_time(events[1]) if cuda else None
            return out
        logprobs = token_logprobs(logits.reshape(-1, vocab), draft_ids.reshape(-1)).view(-1, self.n)
        keep_lens, record = self.select(logprobs)
        if cuda:
            events[1].record(torch.cuda.current_stream(self.device))
        extra = ([record["scores"], record["chosen"].float().view(1)] if not record["fallback"]
                 else [record["predicted"].float().view(1)])
        host = torch.cat([keep_lens.float(), *extra]).tolist()
        keep = [int(k) for k in host[:bs]]
        out = dict(bs=bs, profile_bs=record["profile_bs"], fallback=record["fallback"], keep=keep,
                   keep_total=sum(keep))
        if record["fallback"]:
            out.update(candidates=None, candidate_costs_ms=None, candidate_scores=None, chosen=None,
                       ratio=record["ratio"], predicted_accepted=host[bs])
        else:
            counts, costs, _ = self.candidates(bs)
            scores = host[bs:bs + len(RATIO_NUMS)]
            chosen = int(host[bs + len(RATIO_NUMS)])
            out.update(candidates=list(counts), candidate_costs_ms=list(costs), candidate_scores=scores,
                       chosen=chosen, ratio=None, predicted_accepted=scores[chosen])
        out["select_s"] = time.perf_counter() - started
        out["select_gpu_ms"] = events[0].elapsed_time(events[1]) if cuda else None
        return out


def linear_cost_table(max_bs, num_draft_tokens, a, b):
    """agent_reco recommendation 5: the PR's candidates priced by the run's step cost a + b * (bs + keep).

    ``profile_cost_table``'s dummy step is the drafter forward and the target backbone only (no lm_head,
    sampling, scheduler or host work): its costs grow with the tokens at about the run's slope but miss half of
    the fixed cost, and the ratio (sum of scores) / cost then cuts too much (9B B32: k = 1 at bs >= 24, 1.27
    lost tokens per block). A row for every bs in 1..max_bs (no rounding up to a profiled size)."""
    if not (a > 0 and b > 0):
        raise ValueError(f"step cost: need a > 0, b > 0, got {a}, {b}")
    counts = keep_counts(max_bs, num_draft_tokens, "cpu").tolist()
    return {bs: [float(a) + float(b) * (bs + k) for k in counts[bs]] for bs in range(1, max_bs + 1)}


def keep_ratio(steps):
    """PR keep ratio over D-cut step records: sum over live rows of (keep + 1) / (n + 1), summed counts."""
    kept = total = 0
    for s in steps:
        for keep in s.get("dcut_keep_lens") or []:
            if keep is not None:
                kept += keep + 1
                total += s["dcut_num_draft_tokens"] + 1
    return kept / total if total else None


def describe(policy, num_draft_tokens, max_bs, learned=None):
    """The plan's D-cut section: what a resumed or compared run must share. ``learned``: the plan's record of
    the learned policy's model and cost (params, sha256, cost)."""
    if policy == "learned":
        from . import survival
        return dict(policy=policy, num_draft_tokens=num_draft_tokens, max_bs=max_bs,
                    bs="live rows |U| of the step (finished rows excluded)", profile=None, learned=learned,
                    source="agent_reco recommendation 2 (not vLLM PR #47131's selection; its packed verify)",
                    features=list(survival.DRAFTER_FEATURES),
                    score=("S_j = prod_{i<=j} (1 - sigmoid(w . z_i)), z = standardized drafter features of d_i "
                           "(dflash.draft_stats on the drafter's logits)"),
                    keep_lens=("global top-N of S over the live rows maximizing (bs + sum S) / (a + b * (bs + "
                               "finished rows + N)); a row keeps d_1 .. d_{j-1}, j its first draft outside (all "
                               f"{num_draft_tokens - 1} scored drafts in: all {num_draft_tokens}); finished rows 1 "
                               "input"))
    if is_prefix(policy):
        k = prefix_width(policy)
        return dict(policy=policy, num_draft_tokens=num_draft_tokens, max_bs=max_bs, profile=None,
                    source="fixed-prefix baseline (not vLLM PR #47131's selection; its packed verify)",
                    keep_lens=(f"every live row keeps its first {k - 1} drafts (width {k}: anchor + {k - 1}), whatever "
                               "the drafter's confidence; finished rows 1 input"))
    sizes = vllm_capture_sizes(max_bs, num_draft_tokens)
    section = dict(
        policy=policy, pr=PR_URL, pr_commit=PR_COMMIT, pr_diff_sha256=PR_DIFF_SHA256,
        num_draft_tokens=num_draft_tokens, max_bs=max_bs, bs="live rows |U| of the step (finished rows excluded)",
        fallback_ratio=FALLBACK_RATIO, ratio_nums=list(RATIO_NUMS), ratio_denominator=4,
        score="sum of exp(cumulative draft logprob) over the kept drafts (the bonus token is not counted)",
        keep_lens="scatter_add over the kept drafts' rows; a row verifies x[0 : 1 + keep]; finished rows 1 input",
        logprob="greedy: logits.gather(draft).float() - logsumexp(logits).float() on the drafter's compute_logits "
                "output (bf16), no EOS mask (natural policy)")
    if policy == "auto":
        section.update(
            profile=dict(seq_len=PROFILE_SEQ_LEN, warmups=PROFILE_WARMUPS, steps=PROFILE_STEPS,
                         batch_sizes=list(profile_batch_sizes(sizes, num_draft_tokens, max_bs)),
                         batch_size_rule=("vLLM 0.28 default cudagraph_capture_sizes (max_num_seqs = max_bs, "
                                          f"num_speculative_tokens = {num_draft_tokens}, max_num_batched_tokens = "
                                          f"{VLLM_MAX_NUM_BATCHED_TOKENS}, max graph size {VLLM_DEFAULT_MAX_GRAPH_SIZE}, "
                                          "piecewise: no spec-decode rounding): sizes c with c % (n + 1) == 0 give "
                                          "c / (n + 1) <= max_bs, plus max_bs"),
                         capture_sizes=sizes,
                         dummy_step=("the drafter's forward on [bs, n + 1] (no compute_logits) and the target's "
                                     "backbone (decoder layers + final norm, no lm_head) on bs + keep packed tokens "
                                     "split by divmod over the bs rows (remainder to the first rows), on the decode "
                                     "path (packed from the first layer; static graph path where the run graphs); "
                                     "random prompt of seq_len tokens per row prefilled first (seeded), random "
                                     "verify tokens; never committed"),
                         timing=("per (bs, candidate): warmups, device sync on every GPU, steps dummy steps, device "
                                 "sync; mean host ms (the PR: CUDA events on one device)"),
                         when="once per model worker before the warmup group; excluded from e2e_s/decode_s"))
    else:
        section.update(profile=None, fixed_ratio=policy)
    return section


def _rows(count, length, vocab, seed):
    """Row r's random prompt is the same for every batch size."""
    return [torch.randint(0, vocab, (length,), generator=torch.Generator().manual_seed(seed + row))
            for row in range(count)]


def _split(tokens, rows):
    """``_dummy_run``'s ``divmod``: tokens per row, the remainder one each to the first rows."""
    per, extra = divmod(tokens, rows)
    if per <= 0:
        raise ValueError(f"{tokens} target tokens over {rows} rows")
    return [per + (1 if i < extra else 0) for i in range(rows)]


@torch.inference_mode()
def profile_cost_table(engine, max_bs, *, block_size=16, seed=0, seq_len=PROFILE_SEQ_LEN, warmups=PROFILE_WARMUPS,
                       steps=PROFILE_STEPS, batch_sizes=None, with_logits=False, log=None):
    """``profile_dcut_cost_table`` on ``engine`` (an ``OracleBatchEngine`` packed from the first layer).

    ``with_logits``: also the target's lm_head on the packed tokens and the
    drafter's compute_logits + argmax (the decode forward as it is; not the
    PR's definition -- for the preflight comparison only). Returns
    ``dict(costs_by_bs={bs: [ms per candidate]}, entries=[...], seconds, ...)``.
    """
    from .batch import DraftCache, TargetCache, sync
    from .batch_attention import page_capacity
    from .model import HiddenStateTap, _bound_sliding_layers, _output_head, _raw_input_embeddings
    from .verify_split import SplitGDNTransaction, _stack_owner

    executor = engine.executor
    if executor is None or executor.exit_layer != 0:
        raise ValueError("the D-cut cost table runs the packed-from-the-first-layer verify")
    n = block_size - 1
    sizes = batch_sizes or profile_batch_sizes(vllm_capture_sizes(max_bs, n), n, max_bs)
    counts = keep_counts(max_bs, n, "cpu").tolist()
    config, draft, target = engine.config, engine.draft, engine.target
    runner = executor.runner
    backbone = target if with_logits else _stack_owner(target, executor.layers)
    head = _output_head(target)
    vocab = config.vocab_size
    prompts = _rows(max(sizes), seq_len, vocab, seed)
    noise_rng = torch.Generator().manual_seed(seed + 10_000)
    started = time.perf_counter()
    entries, costs_by_bs, prefill_s = [], {}, {}
    captures_before = dict(runner.stats) if runner is not None else None
    executor.release()
    capacity = seq_len + 2 * block_size
    # A run's draft cache spans prompt + output, so its sliding layers hold two windows; sized to seq_len
    # alone, a window above seq_len would make every dummy step a prompt-sized context.
    window = getattr(draft.config, "sliding_window", None)
    sliding = window and "sliding_attention" in (getattr(draft.config, "layer_types", None) or ())
    draft_capacity = max(capacity, page_capacity(2 * (window + block_size))) if sliding else capacity
    for bs in sizes:
        lengths = [seq_len] * bs
        cache = TargetCache(config, lengths, capacity + (runner.room() if runner is not None else 0),
                            flash_attention=engine.flash_attention)
        dc = DraftCache(draft.config, lengths, draft_capacity, flash_attention=engine.flash_attention)
        tap = HiddenStateTap(target, draft.target_layer_ids, config.num_hidden_layers, engine.draft_device)
        prefill = time.perf_counter()
        features = []
        for row in range(bs):
            pc = _bound_sliding_layers(DynamicCache(config=config))
            with tap:
                target(input_ids=prompts[row].to(engine.device)[None], past_key_values=pc, use_cache=True,
                       logits_to_keep=1)
                features.append(torch.cat(tap.states(), dim=-1))
            cache.import_row(pc, row)
            del pc
        hidden = torch.cat(features)
        del features
        # The run's first draft: the prompt features enter the drafter's history.
        block = torch.full((bs, block_size), draft.mask_token_id, device=engine.draft_device, dtype=torch.long)
        block[:, 0] = torch.randint(0, vocab, (bs,), generator=noise_rng).to(engine.draft_device)
        positions = torch.tensor(lengths, device=engine.draft_device)[:, None] + torch.arange(
            block_size, device=engine.draft_device)
        dc.prepare_context([0] * bs, lengths, hidden.shape[1], block_size)
        ctxpos = torch.arange(hidden.shape[1], device=engine.draft_device)[None].expand(bs, -1)
        draft(target_hidden=hidden, noise_embedding=_raw_input_embeddings(target, block),
              position_ids=torch.cat((ctxpos, positions), -1), past_key_values=dc, use_cache=True)
        # Later steps condition on the last block's features only (feature_lengths = widths).
        context = hidden[:, -block_size:].clone()
        del hidden
        stored = list(dc.stored)
        sync()
        prefill = time.perf_counter() - prefill
        noise = _raw_input_embeddings(target, block)
        row_costs = []
        for ratio_num, keep in zip(RATIO_NUMS, counts[bs]):
            widths = _split(bs + keep, bs)
            vblock = torch.randint(0, vocab, (bs, block_size), generator=noise_rng).to(engine.device)
            vpositions = positions.to(engine.device)
            starts = [n_ - w for n_, w in zip(lengths, widths)]
            ctxpos = torch.tensor(starts, device=engine.draft_device)[:, None] + torch.arange(
                block_size, device=engine.draft_device)

            def dummy_step():
                dc.stored = list(stored)
                dc.prepare_context(starts, widths, block_size, block_size)
                dh = draft(target_hidden=context, noise_embedding=noise, position_ids=torch.cat((ctxpos, positions), -1),
                           past_key_values=dc, use_cache=True)
                if with_logits:
                    logits = draft.compute_logits(dh[:, 1:].to(head.weight.device), head)
                    engine.choose(logits, True)
                cache.prepare(lengths, block_size)
                layout = executor.layout(widths, block_size, cache)
                transaction = SplitGDNTransaction(cache) if engine.gdn_rollback == "prefix" else None
                with executor.split(layout, cache, transaction, outputs=tap.layer_ids), \
                        transaction if transaction is not None else nullcontext(), tap:
                    backbone(input_ids=vblock, position_ids=vpositions,
                             attention_mask=cache.masks(engine.device, config.layer_types,
                                                        getattr(config, "sliding_window", None)),
                             past_key_values=cache, use_cache=True)
                    tap.states()
                return layout

            for _ in range(warmups):
                layout = dummy_step()
            sync()
            timed = time.perf_counter()
            for _ in range(steps):
                dummy_step()
            sync()
            cost = 1e3 * (time.perf_counter() - timed) / steps
            row_costs.append(cost)
            entries.append(dict(bs=bs, ratio_num=ratio_num, keep=keep, target_tokens=bs + keep, widths=widths,
                                physical=layout.physical, cost_ms=cost))
            if log:
                log(f"dcut profile bs={bs} k={ratio_num}/4 keep={keep} T={bs + keep} "
                    f"physical={layout.physical}: {cost:.2f} ms")
        costs_by_bs[bs] = row_costs
        prefill_s[bs] = prefill
        executor.release()
        del cache, dc, context, tap
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    seconds = time.perf_counter() - started
    captures = None
    if runner is not None:
        captures = {k: runner.stats[k] - captures_before[k] for k in captures_before}
    return dict(costs_by_bs=costs_by_bs, entries=entries, batch_sizes=list(sizes), keep_counts=counts,
                seconds=seconds, prefill_s=prefill_s, seq_len=seq_len, warmups=warmups, steps=steps, seed=seed,
                with_logits=with_logits,
                execution="static (graphs)" if runner is not None and runner.graphs else
                          ("static (eager)" if runner is not None else "eager packed"),
                suffix_runner_delta=captures)
