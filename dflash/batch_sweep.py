"""LongBench Pro static-batch sweeps on the current architecture loader.

One process per model/mode keeps the AR baseline free of draft weights.
Decode forwards have B rows; prefill is sequential, as in the batch engine.

The oracle/hardcut comparison (ORACLE_HARDCUT.md) runs one of
oracle-layer-cut, oracle-only, hardcut, dcut per invocation, at one batch size; its
full-width DFlash baseline is a separate ``--modes dflash`` run with the same
documents, B, context, EOS policy and MoE threshold (``--baseline-dir``), and
every run of the bundle is compared with a separate ``--modes ar`` run
(``--ar-dir``).
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import traceback

MODELS = ("qwen3-8b", "qwen3.5-9b", "qwen3.5-35b-a3b", "gemma-4-26b-a4b")
DEFAULT_MODELS = MODELS
# dflash-split: split executor with every row at full width (refactor control).
# dflash-oracle: split executor with oracle cutoffs (oracle-assisted): from a trace
#   (--oracle-source trace-replay) or from a per-step full-width teacher (teacher).
# dflash-teacher-control: the teacher runs, every row stays at full width (timing-method control).
# oracle-layer-cut / oracle-only / hardcut / dcut: the oracle/hardcut comparison, one per invocation.
# dcut: vLLM PR #47131's dynamic draft pruning (dflash/dcut.py) on the packed verify.
SPLIT_MODES = ("dflash-split", "dflash-oracle", "dflash-teacher-control")
ORACLE_EXPERIMENT_MODES = ("oracle-layer-cut", "oracle-only")
# probe / faser: an early cut decided mid-verify from the target's own front output (dflash/early_cut.py).
CUT_MODES = ("probe", "faser", "policy")
EXPERIMENT_MODES = (*ORACLE_EXPERIMENT_MODES, "hardcut", "dcut", *CUT_MODES)
# Experiment modes whose verify is packed from the first decoder layer.
PACKED_MODES = ("oracle-only", "dcut")
SCHEDULERS = ("static", "evict", "admit")
# The modes a non-static scheduler covers (the hardcut's per-row width is a budget over B rows).
SCHEDULER_MODES = ("ar", "dflash", "dcut", *ORACLE_EXPERIMENT_MODES, *CUT_MODES)
MODES = ("ar", "dflash", *SPLIT_MODES, *EXPERIMENT_MODES)
DEFAULT_LAYER_CUT_N = 3
DEFAULT_TOKEN_BUDGET = 144
DEFAULT_EXPERIMENT_DOCUMENTS = 32
DEFAULT_MOE_MAX_DENSE_PAIRS = 256
# Sources a full-width baseline run does not execute: they may differ between
# the baseline record and an experiment record without voiding the comparison.
BASELINE_EXEMPT_SOURCES = ("oracle.py", "verify_split.py", "batch_sweep.py", "dcut.py", "early_cut.py", "survival.py")
PROMPT_MANIFEST_SCHEMA = "dflash.prompt_manifest/1"
# Output tokens per document counted as "early": before a long generation can
# settle into a repeated passage, which the drafter then accepts almost whole.
EARLY_OUTPUT_TOKENS = 1024


def positive_int(value):
    text = str(value).lower()
    try:
        result = int(text[:-1]) * 1024 if text.endswith("k") else int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {value}") from exc
    if result < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return result


def batch_sizes(values):
    result = []
    for value in values:
        for part in value.split(","):
            bounds = part.split("-")
            if len(bounds) == 1:
                result.append(positive_int(part))
            elif len(bounds) == 2:
                lo, hi = map(positive_int, bounds)
                if lo > hi:
                    raise argparse.ArgumentTypeError("batch range must be ascending")
                result.extend(range(lo, hi + 1))
            else:
                raise argparse.ArgumentTypeError(f"invalid batch range: {part}")
    return sorted(set(result))


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(DEFAULT_MODELS),
                   help="default: all four (Gemma-4 included); any subset runs the same settings in order")
    p.add_argument("--context-lengths", "--context-length", "--input-tokens",
                   nargs="+", type=positive_int, required=True)
    p.add_argument("--batch-sizes", "--batch-size", nargs="+",
                   help="inclusive ranges or lists, e.g. 1-32 or 1,2,4,8,16,32 (default 1-32); the oracle/hardcut modes take "
                   "one B (default 16), fixed for the run: no B sweep, no shrinking on OOM, no row replacement")
    p.add_argument("--modes", "--mode", nargs="+", choices=MODES, default=["ar", "dflash"],
                   help="dflash-split: split verify at full width (control); dflash-oracle: split verify "
                   "with oracle cutoffs (oracle-assisted; a trace, or a per-step teacher with --oracle-source "
                   "teacher); dflash-teacher-control: the teacher runs, widths stay full (needs --oracle-source "
                   "teacher). oracle-layer-cut | oracle-only | hardcut | dcut: the oracle/hardcut comparison, exactly "
                   "one per invocation and alone (its full-width baseline is a separate --modes dflash run)")
    p.add_argument("--num-gpus", type=positive_int, default=3)
    p.add_argument("--draft-device", type=int, default=0,
                   help="visible CUDA index of the drafter replica (default 0: with the embedding and the first "
                   "layer block, as in every earlier record); the target placement does not change")
    p.add_argument("--target-gpus", type=positive_int,
                   help="the target's layer blocks on visible devices 0 .. N-1 only (default: all --num-gpus). "
                   "With --num-gpus 4 --target-gpus 3 --draft-device 3 the target keeps the 3-card split of the "
                   "earlier records and the drafter, its context features and its KV have a card of their own")
    p.add_argument("--max-new-tokens", type=positive_int, default=4096)
    p.add_argument("--draft-model",
                   help="drafter checkpoint (path or hub id) instead of the registry's DFlash drafter of the model, "
                   "e.g. a DSpark / DFlash2 drafter converted by queue/dspark_dflash2/convert.py; --block-size must "
                   "be its verify width (anchor + drafts)")
    p.add_argument("--draft-width-untrained", action="store_true",
                   help="with --draft-model: allow a --block-size other than the drafter's trained verify width "
                   "(e.g. 16 for a DSpark / DFlash2 drafter trained on 8, to verify as many tokens as DFlash); "
                   "the drafts past its trained block are outside its training")
    p.add_argument("--first-draft", choices=("batched", "per-row"), default="batched",
                   help="how the first B rows enter the drafter (dflash.batch.BatchEngine.first_draft): one batched, "
                   "prompt-sized first call over a padded [B, longest prompt, taps x H] feature buffer on the drafter's "
                   "card (batched), or each row's first call alone right after its prefill, as an admitted row "
                   "(per-row: no such buffer; what large B fits the drafter card with)")
    p.add_argument("--block-size", type=positive_int, default=16)
    p.add_argument("--reasoning", choices=("on", "off"), default="on")
    p.add_argument("--output-policy", choices=("natural", "fixed"), default="natural")
    p.add_argument("--documents", type=positive_int,
                   help="run every batch size over the same first N documents, in N/B consecutive groups of B, "
                   "instead of only the first B; every batch size must divide N (an error otherwise, never a "
                   f"smaller batch). Oracle/hardcut modes: default {DEFAULT_EXPERIMENT_DOCUMENTS}")
    p.add_argument("--repeats", type=positive_int, default=1)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rope-scaling", choices=("none", "yarn"), default="none")
    p.add_argument("--rope-factor", type=float)
    p.add_argument("--gdn-rollback", choices=("prefix", "snapshot", "replay"), default="prefix",
                   help="GDN state after a verify: accepted-prefix recurrence, per-token snapshots, or mixer replay")
    p.add_argument("--scheduler", choices=SCHEDULERS, default="static",
                   help="modes ar, dflash, dcut, oracle-only, oracle-layer-cut (CONTINUOUS_BATCHING.md): static "
                   "keeps finished rows computed and frozen (every earlier record); evict moves the live rows to "
                   "the front slots once they fit a smaller --evict-buckets size and runs that many rows from the "
                   "next step (no new request joins); admit runs all --documents through B slots: a slot whose "
                   "request finished takes the next document at the step boundary (its prefill runs then), and "
                   "once none waits the rows leave as under evict")
    p.add_argument("--evict-buckets", default="1,2,4,8,16,24,32",
                   help="--scheduler evict/admit: the physical batch sizes, comma separated (default: vLLM's CUDA "
                   "graph capture sizes up to 32), or 'exact' (every size: a finished row leaves at once)")
    p.add_argument("--prompt-ids-from", help="reuse ordered document ids instead of drawing them: a prompt manifest "
                   f"JSON ({PROMPT_MANIFEST_SCHEMA}, e.g. inputs/lbp_8k_32docs.json: ids, order, seed and the expected "
                   "token hashes, checked) or the record directory of an earlier sweep")
    p.add_argument("--moe-max-dense-pairs", type=positive_int, default=DEFAULT_MOE_MAX_DENSE_PAIRS,
                   help="MoE expert dispatch threshold for every target forward (AR, baseline verify, teacher, "
                   "candidate): an expert call of T tokens with top-k routing takes the large-path kernel when "
                   f"T * top_k >= this, the small in-place path when below (default {DEFAULT_MOE_MAX_DENSE_PAIRS}: "
                   "top-8 from T = 32). The comparator is >= at every value: 512 here is not the pre-2026-10-17 "
                   "'> 512' rule")
    p.add_argument("--moe-large-kernel", choices=("fused", "grouped_mm"), default="fused",
                   help="kernel of the expert calls at or above the threshold, every target forward: fused = vLLM's "
                   "Triton fused MoE (device-side expert sort, no host loop; default); grouped_mm = transformers' "
                   "grouped_mm, a host loop over experts on sm86 (every record before 2026-10-17)")
    experiment = p.add_argument_group(
        "oracle/hardcut comparison (modes oracle-layer-cut, oracle-only, hardcut, dcut; ORACLE_HARDCUT.md)")
    experiment.add_argument("--token-budget", type=positive_int,
                            help=f"default {DEFAULT_TOKEN_BUDGET}. hardcut: the fixed verify input positions per step "
                            "(budget / B per row on every target layer; needs budget %% B == 0 and 2 <= budget / B <= "
                            "--block-size). oracle modes and dcut: only the basis of the room and token-layer reports, "
                            "never a cap: retained widths over the budget run as they are and the excess is recorded")
    experiment.add_argument("--oracle-accept-policy", choices=("verify", "force-oracle"),
                            help="oracle modes (default verify): verify commits the candidate's own greedy check on "
                            "the retained prefix; force-oracle commits the teacher's A_i drafts (an oracle-assumption "
                            "performance figure, not a lossless one), correction/bonus from the candidate's logits")
    experiment.add_argument("--oracle-audit", action="store_true",
                            help="oracle modes: checksum the valid KV, GDN states and lengths around every teacher "
                            "(an audit record: its cost is reported and excluded like the teacher's, not a "
                            "performance run)")
    experiment.add_argument("--dcut", default=None,
                            help="mode dcut: 'auto' (default; vLLM PR #47131's selector with its cost table) or a "
                            "fixed ratio in (0, 1] (the selector's fallback branch at that ratio; for tests). 0 is "
                            "rejected: D-cut off is --modes dflash; 'learned' = agent_reco recommendation 2: the drafter-"
                            "only survival model of --dcut-params, global top-N at --dcut-cost, no cost table)")
    experiment.add_argument("--dcut-cost-model", default=None, metavar="A,B",
                            help="--dcut auto: price the PR's candidates by the step cost a + b * (bs + keep) (ms; "
                            "pass_cost_fit.txt, e.g. 9B 85.7,0.190) instead of the profiled table, which is not "
                            "built (agent_reco recommendation 5; not the PR: its dummy step misses lm_head, "
                            "sampling and host work, about half the fixed cost)")
    experiment.add_argument("--dcut-params", default=None,
                            help="--dcut learned: the .npz of queue/probe_cb32/export_drafter_probe.py")
    experiment.add_argument("--dcut-cost", default=None, metavar="A,B",
                            help="--dcut learned: the step cost a (ms) + b (ms per packed verify token) * tokens of "
                            "this model and placement (visualization_batch/probe_faser_cb32_20261111/v3/"
                            "pass_cost_fit.txt; e.g. 9B 85.7,0.190)")
    experiment.add_argument("--cut-params", default=None,
                            help="modes probe and faser (one model): probe = the .npz of "
                            "queue/probe_cb32/export_probe.py (layer, PCA, standardization, logistic weights, "
                            "theta); faser = a JSON {\"layer\": l, \"k\": K_l} (the exit layer and its rank "
                            "threshold)")
    experiment.add_argument("--policy-decode", choices=("argmax", "bayes"), default=None,
                            help="--mode policy: K = argmax pi (default) or the action of the highest expected reward")
    experiment.add_argument("--probe-drafter-stats", choices=("single_pass", "torch"), default=None,
                            help="mode probe: the drafter log p / entropy / margin by one read of the logits "
                            "(dflash/draft_stats.py; default) or by the earlier multi-pass fp32 torch code (the "
                            "first 2026-11-11 9B runs: about 16 ms per step at B = 32)")
    experiment.add_argument("--probe-cut-rule", choices=("theta", "survival", "price"), default=None,
                            help="mode probe: theta (default) = the first row with score > the exported theta; "
                            "survival = the first row whose survival prod (1 - sigmoid(score)) < the exported "
                            "s_surv (an export_probe_survival.py .npz; agent_reco recommendation 4); "
                            "price = the load-aware global top-N of the survival prod (1 - sigmoid(score)) over the "
                            "step's live rows, maximizing committed / (a + b * tokens + ovh) (agent_reco "
                            "recommendation 1; needs --probe-cost)")
    experiment.add_argument("--probe-cost", default=None, metavar="A,B,OVH",
                            help="mode probe, --probe-cut-rule price: the step cost a (ms) + b (ms per verify input "
                            "token) * tokens + ovh (ms of the split path) of this model and card placement "
                            "(visualization_batch/probe_faser_cb32_20261111/v3/pass_cost_fit.txt; e.g. 9B "
                            "85.7,0.190,4.1). Not D-cut's profiled table: its intercept misses the fixed costs")
    experiment.add_argument("--verify-graphs", choices=("auto", "on", "off"),
                            help="modes ar, dflash, oracle-layer-cut, oracle-only, hardcut, dcut: run every decoder "
                            "layer of the DFlash verify (ar: of the decode step) by CUDA graphs -- the rectangular "
                            "[B, q] layers (dflash and hardcut: all; oracle-layer-cut: the first L_e; ar: [B, 1]) "
                            "with one graph per device segment, the packed suffix (oracle modes, dcut) on the static "
                            "path (packed T padded to a multiple of 8, MoE: at least the first count on the large "
                            "expert path) with one graph per device and padded count; captured once per run and "
                            "replayed, the capture excluded from decode_s like the teacher (the teacher stays "
                            "eager). auto: on where the target has only full-attention and GDN layers (Qwen3, "
                            "Qwen3.5), off otherwise (Gemma-4: sliding and wide-head layers stay eager); ar on a "
                            "MoE target whose B-token expert calls take the small path (no capture) stays eager "
                            "unless --ar-moe-path fused. Absent: every verify eager (earlier plans unchanged). A "
                            "baseline and its oracle/hardcut runs must agree per model (--baseline-dir checks it)")
    experiment.add_argument("--baseline-dir",
                            help="record directory of a separate full-width --modes dflash run under the same "
                            "conditions; the summary computes ratios only when documents, B, context, EOS, dtype, "
                            "placement, MoE threshold and baseline sources match, and records why not otherwise")
    experiment.add_argument("--ar-dir",
                            help="any mode but ar: record directory of a separate --modes ar run under the same "
                            "conditions, for the vs-AR columns (the same rules as --baseline-dir, except that the "
                            "per-model graph flag and the AR-only MoE override are shown, not required equal)")
    experiment.add_argument("--ar-moe-path", choices=("threshold", "fused"), default=None,
                            help="mode ar only: the expert path of the AR decode steps. threshold (default): the "
                            "--moe-max-dense-pairs rule (35B at B=16: T * top_k = 128, the small path, eager); "
                            "fused: every AR decode expert call on the fused kernel (an explicit AR-only exception, "
                            "recorded in the plan and moe_dispatch; capturable)")
    oracle = p.add_argument_group("oracle cutoff (oracle-assisted; acquisition cost excluded)")
    oracle.add_argument("--oracle-source", choices=("trace-replay", "teacher"),
                        help="where dflash-oracle cutoffs come from: trace-replay (default; a collected trace, exact "
                        "replay or oracle_mismatch) or teacher (method B: a full-width verify of each step's own "
                        "block, between device syncs, its time subtracted from decode_s)")
    exit_group = oracle.add_mutually_exclusive_group()
    exit_group.add_argument("--layer-cut-n", type=positive_int,
                            help=f"L_e = floor(L / N) decoder layers see the full block (integer division; default "
                            f"{DEFAULT_LAYER_CUT_N}: 36 -> 12, 32 -> 10, 40 -> 13, 30 -> 10; 1 <= L_e < L required). "
                            "oracle-layer-cut and the dflash-split/-oracle/-teacher-control modes")
    exit_group.add_argument("--oracle-exit-layer", type=positive_int,
                            help="L_e directly (dflash-split/-oracle/-teacher-control only): number of decoder "
                            "layers that see the full block")
    oracle.add_argument("--oracle-trace-dir", help="traces collected by a --oracle-collect-dir run (dflash-oracle only)")
    oracle.add_argument("--oracle-collect-dir", help="record full-width dflash labels here (modes: dflash only)")
    oracle.add_argument("--oracle-validation", choices=("strict", "minimal"),
                        help="dflash-oracle checks: strict (audit: prefix fingerprints, block before verify, "
                        "per-step commits; default) or minimal (performance: identity, block and acceptance)")
    oracle.add_argument("--prefix-diagnostic-steps", type=positive_int,
                        help="stop after N decode steps and time phases with device syncs (dflash modes only); "
                        "a separate diagnostic run, never the performance record")
    p.add_argument("--record-dir", default="record_arch_batch/longbench_pro")
    p.add_argument("--dry-run", action="store_true", help="print the grid without loading models or data")
    p.add_argument("--resume", action="store_true", help="skip complete conditions with an identical plan")
    p.add_argument("--worker", nargs=2, metavar=("MODEL", "MODE"), help=argparse.SUPPRESS)
    return p


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str) + "\n")
    tmp.replace(path)


def make_plan(args):
    plan = dict(schema="dflash.batch_sweep/1", models=args.models,
        context_lengths=args.context_lengths, batch_sizes=args.batch_sizes,
        modes=args.modes, num_gpus=args.num_gpus, max_new_tokens=args.max_new_tokens,
        block_size=args.block_size, reasoning=args.reasoning,
        output_policy=args.output_policy, repeats=args.repeats, warmup=args.warmup,
        seed=args.seed, rope_scaling=args.rope_scaling, rope_factor=args.rope_factor,
        source_sha256=source_hashes(),
        prompt_source="longbench-pro", prompt_policy="distinct documents; shared ordered IDs across models; batch takes first B",
        prompt_ids_from=args.prompt_ids_from,
        prefill_policy="sequential_unchunked", static_finished_rows="computed_and_frozen",
        attention_backend="flash_paged", flash_num_splits=1,
        gdn_rollback=args.gdn_rollback,
        gdn_decode_kernel="hf_default" if args.gdn_rollback == "replay" else "dflash_fused_recurrent",
        conditions=[dict(model=m, context_length=s, batch_size=b, mode=mode)
                    for m in args.models for mode in args.modes
                    for s in args.context_lengths for b in args.batch_sizes])
    if args.documents:
        # Absent without the flag, so earlier record directories keep an identical plan.
        plan.update(documents=args.documents, prompt_policy="distinct documents; shared ordered IDs across models; "
            "every batch size covers the first N in consecutive groups of B; warmup on the first group")
    if getattr(args, "oracle", None):
        # Also absent unless an oracle option or mode is used.
        plan["oracle"] = args.oracle
    if getattr(args, "prefix_diagnostic_steps", None):
        plan["prefix_diagnostic_steps"] = args.prefix_diagnostic_steps
    if getattr(args, "draft_device", 0):
        # Absent at the default, so earlier record directories keep an identical plan.
        plan["draft_device"] = args.draft_device
    if getattr(args, "target_gpus", None) not in (None, args.num_gpus):
        # Absent when the target uses every visible device (every earlier record).
        plan["target_gpus"] = args.target_gpus
    if getattr(args, "first_draft", "batched") != "batched":
        # Absent at the default (every earlier record): BatchEngine.first_draft.
        plan["first_draft"] = args.first_draft
    if getattr(args, "scheduler", "static") != "static":
        # Absent under static, so earlier record directories keep an identical plan.
        plan.update(scheduler=args.scheduler, static_finished_rows="evicted",
                    evict_buckets=list(args.evict_bucket_sizes) if args.evict_bucket_sizes else "exact",
                    cb_effects=dict(evict=True, admit=args.scheduler == "admit"))
        if args.scheduler == "admit":
            plan.update(prompt_policy="distinct documents; shared ordered IDs across models; all N documents "
                        "through B slots in one run, the first B prefilled first, each later one admitted in order "
                        "into the first slot freed by a finished request (at a step boundary); warmup on the first "
                        "B documents (no queue)")
    from .fastpath import moe_dispatch_policy
    # Every target forward of every mode, AR included, takes this dispatch (an AR plan records its override).
    plan["moe_dispatch"] = moe_dispatch_policy(getattr(args, "moe_max_dense_pairs", DEFAULT_MOE_MAX_DENSE_PAIRS),
                                               getattr(args, "moe_large_kernel", "fused"))
    if "ar" in args.modes and getattr(args, "ar_moe_path", None):
        # Absent without the flag, so earlier AR plans stay identical.
        plan["ar_moe_path"] = args.ar_moe_path
        plan["moe_dispatch"]["ar_override"] = ar_override(args)
    if args.prompt_ids_from and Path(args.prompt_ids_from).is_file():
        plan["prompt_manifest_sha256"] = hashlib.sha256(Path(args.prompt_ids_from).read_bytes()).hexdigest()
    if getattr(args, "verify_graphs_plan", None):
        # Absent without --verify-graphs, so earlier record directories keep an identical plan.
        plan["verify_graphs"] = args.verify_graphs_plan
    if getattr(args, "experiment", None):
        plan["experiment"] = args.experiment
    # Not part of the run's identity (see plan_identity): the pointers only feed the summary.
    comparison = {}
    if getattr(args, "baseline_dir", None):
        comparison.update(baseline_dir=str(Path(args.baseline_dir).resolve()), baseline_mode="dflash")
    if getattr(args, "ar_dir", None):
        comparison.update(ar_dir=str(Path(args.ar_dir).resolve()), ar_mode="ar")
    if comparison:
        plan["comparison"] = comparison
    return plan


def ar_override(args):
    """The AR decode's forced expert path (None: the threshold rule)."""
    return "fused" if getattr(args, "ar_moe_path", None) == "fused" else None


def plan_identity(plan):
    """What a resumed run must share with the record directory: the plan without the baseline/AR pointers."""
    return {key: value for key, value in plan.items() if key != "comparison"}


def resolve_comparison(args):
    """Check --ar-dir and --ar-moe-path before any model loads."""
    if args.ar_dir and "ar" in args.modes:
        raise ValueError("--ar-dir points the other runs at an AR record; an AR run is the reference itself")
    if args.ar_moe_path and "ar" not in args.modes:
        raise ValueError("--ar-moe-path sets the expert path of the AR decode: --modes ar only")


def parse_cost(text, names, flag):
    """``a,b[,ovh]`` -> floats; a > 0, b > 0, any further term >= 0, all finite."""
    parts = [x.strip() for x in str(text).split(",")]
    if len(parts) != len(names):
        raise ValueError(f"{flag} wants {','.join(names)}; got {text!r}")
    try:
        values = [float(x) for x in parts]
    except ValueError:
        raise ValueError(f"{flag} wants {len(names)} numbers {','.join(names)}; got {text!r}") from None
    if (not all(map(math.isfinite, values)) or not (values[0] > 0 and values[1] > 0)
            or any(v < 0 for v in values[2:])):
        raise ValueError(f"{flag}: need a > 0, b > 0, ovh >= 0, got {text!r}")
    return values


def parse_probe_cost(text):
    """``a,b,ovh`` (ms, ms per verify input token, ms) -> dict."""
    return dict(zip(("a", "b", "ovh"), parse_cost(text, ("a", "b", "ovh"), "--probe-cost")))


def dcut_section(dcut, policy, args, batch, learned):
    """The plan's D-cut section; with --dcut-cost-model the PR's selection over a + b * tokens, no profile."""
    section = dcut.describe(policy, args.block_size - 1, batch, learned=learned)
    if args.dcut_cost_model is not None:
        a, b = parse_cost(args.dcut_cost_model, ("a", "b"), "--dcut-cost-model")
        section.update(cost_model=dict(a=a, b=b), profile=None,
                       cost_rule=("agent_reco #5: candidate k of bs live rows costs a + b * (bs + keep_counts[bs][k]) "
                                  "ms, a row for every bs (no profiled table, no rounding up); not the PR"))
    return section


def read_learned_params(path, block_size):
    """The plan's record of a drafter survival export (``--dcut learned``)."""
    import numpy as np
    path = Path(path).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as p:
        if "kind" not in p.files or str(p["kind"]) != "drafter_survival":
            raise ValueError(f"--dcut-params {path}: not a drafter survival export")
        if int(p["block_size"]) != block_size:
            raise ValueError(f"--dcut-params fit on blocks of {int(p['block_size'])}, --block-size {block_size}")
        return dict(params=str(path), sha256=digest, lam=float(p["lam"]), block_size=int(p["block_size"]),
                    check=json.loads(str(p["check"])))


def read_cut_params(mode, path):
    """The plan's record of an early-cut detector: its layer and what fixes its decision."""
    path = Path(path).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if mode == "probe":
        import numpy as np
        with np.load(path, allow_pickle=False) as p:
            out = dict(params=str(path), sha256=digest, layer=int(p["layer"]), theta=float(p["theta"]),
                       budget=float(p["budget"]), lam=float(p["lam"]), block_size=int(p["block_size"]),
                       reproduces_offline_confusion=bool(p["reproduces"]))
            if "head" in p.files:  # export_probe_survival.py (agent_reco #4)
                out.update(head=str(p["head"]), n_drafter=int(p["n_drafter"]), s_surv=float(p["s_surv"]))
            return out
    if mode == "policy":
        import torch
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        return dict(params=str(path), sha256=digest, layer=int(ckpt["layer"]), num_layers=int(ckpt["num_layers"]),
                    block_size=int(ckpt["block_size"]), stage=ckpt.get("stage"), cfg=ckpt.get("cfg"),
                    seed=ckpt.get("seed"), config=ckpt["config"])
    spec = json.loads(path.read_text())
    return dict(spec, params=str(path), sha256=digest, layer=int(spec["layer"]), k=float(spec["k"]))


def resolve_experiment(args):
    """Check an oracle/hardcut invocation before any model loads; return the plan's experiment section or None.

    One of oracle-layer-cut, oracle-only, hardcut, alone, at one batch size.
    Raises ValueError for any option the run would otherwise ignore, mix or
    silently change (mode-specific options of another mode included).
    """
    chosen = [m for m in args.modes if m in EXPERIMENT_MODES]
    own = dict(token_budget="--token-budget", oracle_accept_policy="--oracle-accept-policy",
               oracle_audit="--oracle-audit", baseline_dir="--baseline-dir", dcut="--dcut",
               cut_params="--cut-params")
    if not chosen:
        given = [flag for name, flag in own.items() if getattr(args, name)]
        if given:
            raise ValueError(f"{', '.join(given)}: options of the oracle/hardcut modes ({', '.join(EXPERIMENT_MODES)})")
        return None
    mode = chosen[0]
    if len(args.modes) != 1:
        raise ValueError(f"one oracle/hardcut mode per invocation and nothing else (got {' '.join(args.modes)}); "
                         "the full-width baseline is a separate --modes dflash run, given to --baseline-dir")
    if len(args.batch_sizes) != 1:
        raise ValueError(f"{mode} runs one batch size per invocation (got {args.batch_sizes}): no batch sweep")
    legacy = dict(oracle_source="--oracle-source", oracle_trace_dir="--oracle-trace-dir",
                  oracle_collect_dir="--oracle-collect-dir", oracle_validation="--oracle-validation",
                  oracle_exit_layer="--oracle-exit-layer", prefix_diagnostic_steps="--prefix-diagnostic-steps")
    given = [flag for name, flag in legacy.items() if getattr(args, name) is not None]
    if given:
        raise ValueError(f"{', '.join(given)}: options of the dflash-split/-oracle/-teacher-control modes, not of {mode}")
    oracle_mode = mode in ORACLE_EXPERIMENT_MODES
    if args.layer_cut_n is not None and mode != "oracle-layer-cut":
        raise ValueError(f"--layer-cut-n sets the layer boundary of oracle-layer-cut; {mode} has none")
    if not oracle_mode:
        given = [own[name] for name in ("oracle_accept_policy", "oracle_audit") if getattr(args, name)]
        if given:
            raise ValueError(f"{', '.join(given)}: options of the oracle modes; {mode} has no teacher")
    if args.dcut is not None and mode != "dcut":
        raise ValueError(f"--dcut sets the D-cut policy of --modes dcut, not of {mode}")
    learned = (args.dcut or "").strip() == "learned"
    if args.dcut_cost_model is not None and (mode != "dcut" or (args.dcut or "auto").strip() != "auto"):
        raise ValueError("--dcut-cost-model belongs to --mode dcut --dcut auto")
    for name, flag in (("dcut_params", "--dcut-params"), ("dcut_cost", "--dcut-cost")):
        if (getattr(args, name) is not None) != learned:
            raise ValueError(f"{flag}: required by --dcut learned and only by it")
    if (args.cut_params is not None) != (mode in CUT_MODES):
        raise ValueError(f"--cut-params: required by modes {', '.join(CUT_MODES)} and only by them (mode {mode})")
    cut = None
    if mode in CUT_MODES:
        if len(args.models) != 1:
            raise ValueError(f"{mode}: --cut-params belongs to one model, got {args.models}")
        cut = read_cut_params(mode, args.cut_params)
        if mode == "policy":
            cut["decode"] = args.policy_decode or "argmax"
            if cut["block_size"] != args.block_size:
                raise ValueError(f"policy trained on blocks of {cut['block_size']}, --block-size {args.block_size}")
        elif args.policy_decode is not None:
            raise ValueError(f"--policy-decode belongs to --mode policy, not {mode}")
        if mode == "probe":
            cut["drafter_stats"] = args.probe_drafter_stats or "single_pass"
            cut["cut_rule"] = args.probe_cut_rule or "theta"
            if (cut["cut_rule"] == "price") != (args.probe_cost is not None):
                raise ValueError("--probe-cost: required by --probe-cut-rule price and only by it")
            if args.probe_cost is not None:
                cut["cost"] = parse_probe_cost(args.probe_cost)
            if cut["cut_rule"] == "survival" and "s_surv" not in cut:
                raise ValueError("--probe-cut-rule survival needs an export_probe_survival.py --cut-params (s_surv)")
    for name, flag in (("probe_drafter_stats", "--probe-drafter-stats"), ("probe_cut_rule", "--probe-cut-rule"),
                       ("probe_cost", "--probe-cost")):
        if getattr(args, name) is not None and mode != "probe":
            raise ValueError(f"{flag} belongs to --mode probe, not {mode}")
    if args.block_size < 2:
        raise ValueError(f"{mode} needs a drafted block: --block-size >= 2")
    if args.gdn_rollback != "prefix":
        raise ValueError(f"{mode} supports --gdn-rollback prefix only")
    batch = args.batch_sizes[0]
    budget = args.token_budget or DEFAULT_TOKEN_BUDGET
    if mode == "hardcut" and (budget % batch or not 2 <= budget // batch <= args.block_size):
        raise ValueError(f"hardcut needs budget % B == 0 and 2 <= budget / B <= --block-size ({args.block_size}): "
                         f"budget {budget} over B={batch} is {budget / batch:g} inputs per row")
    from transformers import AutoConfig
    from .arch import models, taxonomy
    from .verify_split import EXECUTION_LAYOUT, PACKED_LAYOUT, exit_layer
    from . import oracle

    n = args.layer_cut_n or DEFAULT_LAYER_CUT_N
    layers = {}
    for key in args.models:
        text = taxonomy.text_config(AutoConfig.from_pretrained(models.resolve(key).target))
        count = text.num_hidden_layers
        if mode == "oracle-layer-cut":
            layers[key] = dict(num_layers=count, exit_layer=exit_layer(count, n=n), rule=f"floor({count} / {n})")
        elif mode in PACKED_MODES:
            layers[key] = dict(num_layers=count, exit_layer=0, rule="packed from the first decoder layer")
        elif mode in CUT_MODES:
            if not 1 <= cut["layer"] < count:
                raise ValueError(f"{mode}: layer {cut['layer']} outside 1 .. {count - 1}")
            layers[key] = dict(num_layers=count, exit_layer=cut["layer"], rule=f"the {mode} detector's layer")
        else:
            layers[key] = dict(num_layers=count, exit_layer=None, rule="every layer verifies budget / B per row")
    section = dict(mode=mode, batch_size=batch, documents=args.documents, groups=args.documents // batch,
                   draft_block_size=args.block_size,
                   draft_width=f"[B, {args.block_size}]: anchor + {args.block_size - 1} draft candidates per row",
                   token_budget=budget, layers=layers, finished_row_policy="computed_and_frozen",
                   finished_rows=("finished rows keep their batch slot and are computed (their inputs counted in "
                                  "finished_row_input_tokens) but commit nothing and advance no length, cache or "
                                  "state"))
    scheduler = getattr(args, "scheduler", "static")
    if scheduler != "static":
        # Absent under static: earlier experiment sections unchanged.
        section.update(scheduler=scheduler, finished_row_policy="evicted",
                       groups=1 if scheduler == "admit" else section["groups"],
                       finished_rows=("finished rows leave the physical batch at the next step boundary once the "
                                      "live rows fit a smaller --evict-buckets size (a bucket's spare slots keep "
                                      "finished rows, computed and frozen at finished_row_width inputs)"
                                      + ("; under admit a waiting document takes a finished row's slot first, "
                                         "and the rows leave once none waits" if scheduler == "admit" else "")))
    if mode == "hardcut":
        width = budget // batch
        section.update(verify_width=width, finished_row_width=width, verify_inputs_per_step=batch * width, unused_budget=budget - batch * width,
                       execution_layout="full_block_prefix_all_layers",
                       token_budget_role=(f"fixed verify: every target decoder layer processes B x {width} = "
                                          f"{batch * width} input positions per decode step (anchor + {width - 1} "
                                          "drafts per row, finished rows included), whatever the acceptance, the "
                                          "finished rows or the remaining output; prefill excluded"),
                       acceptance="normal greedy target verify of the retained prefix; no oracle labels, no teacher",
                       draft=(f"the drafter still proposes [B, {args.block_size}]; drafts past input {width - 1} are "
                              "never verified (not block_size = budget / B)"))
        kind = "hardcut_performance"
    elif mode == "dcut":
        from . import dcut
        policy = dcut.parse_policy(args.dcut if args.dcut is not None else "auto")
        learned = None
        if policy == "learned":
            if len(args.models) != 1:
                raise ValueError(f"--dcut learned: --dcut-params belongs to one model, got {args.models}")
            learned = read_learned_params(args.dcut_params, args.block_size)
            a, b = parse_cost(args.dcut_cost, ("a", "b"), "--dcut-cost")
            learned["cost"] = dict(a=a, b=b)
        section.update(
            dcut=dcut_section(dcut, policy, args, batch, learned), execution_layout=PACKED_LAYOUT,
            verify_width=("live rows: 1 + keep (the anchor and the drafts D-cut keeps; the selection runs on the "
                          "step's live rows only, bs = |U|), packed from the first decoder layer; finished rows: 1 "
                          "(the anchor; computed_and_frozen)"),
            finished_row_width=1, suffix_execution=SUFFIX_EXECUTION,
            token_budget_role=("report basis only (rooms, token-layer work); never caps a width: the selection's "
                               "candidates are |U| + keep_counts[|U|] packed inputs (B = 16 all live: 64, 128, 192, "
                               "256)"),
            acceptance="normal greedy target verify of each row's kept prefix; no oracle labels, no teacher",
            commit_policy="the candidate commits its own greedy check of the kept prefix and the correction/bonus "
                          "after it; a row with keep 0 commits 1 token",
            draft=f"the drafter proposes [B, {args.block_size}] for every row (finished rows included), as dflash",
            timing_policy=("decode_s keeps the draft, the D-cut selection and its host copy of the keep lengths (the "
                           "step's first wait on the drafter; no added sync; dcut_select_s), the packed verify, "
                           "sampling, commit and feature/cache update; graph captures are excluded like the other "
                           "modes'; the cost table is built once per model worker before the warmup group, in no "
                           "timed interval (its time is recorded)"))
        kind = f"dcut_{policy if policy in ('auto', 'learned') else 'prefix' if dcut.is_prefix(policy) else 'fixed'}_performance"
        if section["dcut"].get("cost_model"):
            kind = "dcut_auto_costmodel_performance"
    elif mode in CUT_MODES:
        price = mode == "probe" and cut.get("cut_rule") == "price"
        mlp = mode == "probe" and cut.get("head") == "mlp"
        detector = (("multiset probe: PCA-32 of h_l + drafter log p / entropy / margin, position and cumulative / "
                     "prefix-min / previous log p, MLP head, " if mlp else
                     "multiset linear probe: PCA-32 of h_l + drafter log p / entropy / margin and position, logistic, ")
                    + ("survival prod (1 - sigmoid(score)), global top-N over the live rows at the step cost "
                       "a + b * tokens + ovh" if price else
                       "first row with survival prod (1 - sigmoid(score)) < s_surv" if cut.get("cut_rule") == "survival"
                       else "first row with score > theta") if mode == "probe" else
                    ("first-rejection policy pi(r | s) (dflash.rejection_policy, stage "
                     f"{cut.get('stage')}): h_l of rows 0..q-2 + drafter log p / entropy / margin, Transformer "
                     f"encoder; K = {'argmax pi' if cut.get('decode') == 'argmax' else 'argmax expected reward'}")
                    if mode == "policy" else
                    "FASER early exit at one layer: logit lens (target final norm + LM head, model dtype) rank of "
                    "the next draft >= K_l flags a row; every row after the first flagged one leaves")
        section.update(
            early_cut=dict(cut, detector=detector), execution_layout=EXECUTION_LAYOUT,
            verify_width=(f"live rows: K (the detector's first cut row; none: {args.block_size}); the first L_e = "
                          f"layer layers see the whole [B, {args.block_size}] block (spare rows included), the rest "
                          "the retained prefix, packed; finished rows: 1 (computed_and_frozen)"),
            finished_row_width=1, suffix_execution=SUFFIX_EXECUTION,
            token_budget_role="report basis only (rooms, token-layer work); never caps a width",
            acceptance="normal greedy target verify of each row's kept prefix; no oracle labels, no teacher",
            commit_policy="the candidate commits its own greedy check of the kept prefix and the correction/bonus",
            draft=f"the drafter proposes [B, {args.block_size}] for every row, as dflash",
            timing_policy=("decode_s keeps the draft, the detector (probe: drafter statistics after the draft; "
                           "both: the score / lens at the boundary layer), its mid-forward host read-back of the "
                           "widths, the layout build, the packed suffix, sampling, commit and the feature/cache "
                           "update; graph captures are excluded like the other modes'"))
        kind = f"{mode}_performance"
    else:
        policy = args.oracle_accept_policy or "verify"
        section.update(
            layer_cut_n=n if mode == "oracle-layer-cut" else None, accept_policy=policy,
            execution_layout=EXECUTION_LAYOUT if mode == "oracle-layer-cut" else PACKED_LAYOUT,
            verify_width=("live rows: teacher A_i + 1 (anchor + accepted drafts), packed; finished rows: 1 "
                          "(the anchor; computed_and_frozen)" + (f"; the first {n} layers see the whole "
                          f"[B, {args.block_size}] block, finished rows included" if mode == "oracle-layer-cut" else "")),
            finished_row_width=1, suffix_execution=SUFFIX_EXECUTION,
            token_budget_role=("report basis only (rooms, token-layer work); never caps a width or a row: "
                               "retained inputs over the budget run as they are and show as negative rooms"),
            oracle_source=("teacher: full-width verify of each step's own drafted block, from the candidate's "
                           "pre-commit state, restored before the candidate's verify"),
            label_definition=oracle.LABEL_DEFINITION.replace(
                "full-width greedy target", "full-width greedy target of a per-step teacher verify"),
            commit_policy=("verify: the candidate commits its own greedy check of the retained prefix; label "
                           "disagreements are counted (label_agreement), never forced" if policy == "verify" else
                           "force-oracle: the candidate commits the teacher's A_i drafts (EOS and the output cap "
                           "still clip); correction/bonus and the next features come from the candidate forward. "
                           "An oracle-assumption performance figure: outputs may leave the greedy path"),
            state_audit=bool(args.oracle_audit),
            timing_policy=("per step: device sync, [audit checksums], GDN conv-window save, full-width teacher "
                           "forward, restore, device sync; that interval is subtracted from e2e_s, decode_s and the "
                           "output timestamps (wall_* keep the wall clock). decode_s keeps the draft, candidate "
                           "verify, sampling, commit, GDN rollback and feature/cache update. Not a deployable "
                           "end-to-end speedup: the syncs remove CPU/GPU overlap (dflash-teacher-control measures "
                           "that bias)"))
        kind = f"{mode}_{policy}_{'audit' if args.oracle_audit else 'performance'}"
    section.update(measurement_kind=kind, acquisition_excluded=mode in ORACLE_EXPERIMENT_MODES)
    return section


SUFFIX_EXECUTION = (
    "static (plan verify_graphs true for the model): the candidate's packed suffix padded to a multiple of 8 tokens "
    "(MoE: at least the first count on the large expert path), one CUDA graph per device and padded count, captured "
    "at its first step and replayed; padding tokens end the last row's causal attention sequence with their KV "
    "right after its tokens (outputs dropped), drop their GDN outputs and take token 0's experts; the capture is "
    "excluded from decode_s like the teacher. eager (no verify_graphs, or false for the model): unpadded, every "
    "kernel launched by the host")
VERIFY_GRAPH_MODES = ("ar", "dflash", *EXPERIMENT_MODES)


def graph_covered(text_config):
    """Whether the graph runners cover this target: Qwen3 / Qwen3.5 stacks of full-attention and GDN layers
    (``rect_graphs.supported`` and ``SplitExecutor`` check again on the loaded model)."""
    types = set(getattr(text_config, "layer_types", None) or ["full_attention"])
    return text_config.model_type.startswith("qwen3") and types <= {"full_attention", "linear_attention"}


def resolve_verify_graphs(args):
    """The plan's ``verify_graphs`` section, or None without --verify-graphs (every verify eager)."""
    setting = getattr(args, "verify_graphs", None)
    if setting is None:
        return None
    other = [m for m in args.modes if m not in VERIFY_GRAPH_MODES]
    if other:
        raise ValueError(f"--verify-graphs: modes {', '.join(VERIFY_GRAPH_MODES)} only, not {' '.join(other)}")
    from transformers import AutoConfig
    from .arch import models, taxonomy
    from . import fastpath
    covered, ar, notes = {}, {}, {}
    for key in args.models:
        text = taxonomy.text_config(AutoConfig.from_pretrained(models.resolve(key).target))
        static = graph_covered(text)
        if setting == "on" and not static:
            raise ValueError(f"--verify-graphs on: {key} has layers the graph path does not cover "
                             "(sliding or wide-head attention)")
        covered[key] = static and setting != "off"
        if "ar" in args.modes:
            # The AR step's expert calls have T = B tokens; the small path syncs the host (torch.unique).
            top_k = (getattr(text, "num_experts_per_tok", None) or getattr(text, "top_k_experts", None)
                     if getattr(text, "num_experts", None) else None)
            small = [b for b in args.batch_sizes if top_k and ar_override(args) is None and fastpath.moe_path(
                b, top_k, args.moe_max_dense_pairs, args.moe_large_kernel) == "small"]
            ar[key] = covered[key] and not small
            if covered[key] and small:
                if setting == "on":
                    raise ValueError(f"--verify-graphs on: {key} AR at B={small} takes the small expert path, which "
                                     "no graph captures (--ar-moe-path fused, or --verify-graphs auto)")
                notes[key] = (f"ar: B={small} x top-{top_k} < {args.moe_max_dense_pairs}: the decode step's expert "
                              "calls take the small path (torch.unique syncs the host), so the AR step stays eager "
                              "(--ar-moe-path fused graphs it)")
    section = dict(setting=setting, models=covered)
    if "ar" in args.modes:
        # The AR run's own flag per model: the dflash-shaped flag (models) may hold where its [B, 1] step cannot.
        section.update(ar_models=ar, notes=notes)
    return dict(section, execution=(
        "per model with models[key] true: every verify decoder layer by CUDA graphs. The rectangular [B, q] layers "
        "(dflash and hardcut: all; oracle-layer-cut: the first L_e) by one graph per device segment, captured at "
        "the run's first verify, with the step's KV write positions and used lengths in fixed device storage and "
        "the flash key bound at the cache capacity; the oracle modes' packed suffix on the static path (see "
        "experiment.suffix_execution). Same kernels and inputs as the eager forward (tests: bitwise equal). A "
        "capture (eager warmup + capture, between device syncs) is subtracted from e2e_s, decode_s and the output "
        "timestamps; wall_* keep it. Expert calls off the fused path (T * top_k below the threshold) and the "
        "teacher verify stay eager. false: the eager verify of the plan without the flag. ar: the [B, 1] decode "
        "step's layers by the same rectangular runner (GDN state advanced in the forward, finished rows frozen by a "
        "per-row step count in fixed storage); ar_models gives its flag per model"))


def verify_graphs_for(plan, model, mode=None):
    """Whether ``plan`` ran ``model``'s verify (``mode`` 'ar': its AR step) by CUDA graphs."""
    section = plan.get("verify_graphs") or {}
    flags = section.get("ar_models") if mode == "ar" and "ar_models" in section else section.get("models")
    return bool((flags or {}).get(model, False))


def resolve_oracle(args):
    """Check the oracle options before any model loads; return the plan's oracle section or None.

    Raises ValueError for a combination the run would otherwise ignore or mix.
    """
    split = [m for m in args.modes if m in SPLIT_MODES]
    collect = args.oracle_collect_dir is not None
    exit_given = args.layer_cut_n is not None or args.oracle_exit_layer is not None
    if exit_given and not split and not args.prefix_diagnostic_steps:
        raise ValueError("--layer-cut-n / --oracle-exit-layer need --modes dflash-split, dflash-oracle, "
                         "dflash-teacher-control, oracle-layer-cut (or a prefix diagnostic)")
    if args.oracle_trace_dir and "dflash-oracle" not in args.modes:
        raise ValueError("--oracle-trace-dir is for --modes dflash-oracle")
    if "dflash-oracle" in args.modes and not args.oracle_trace_dir and args.oracle_source != "teacher":
        raise ValueError("dflash-oracle needs --oracle-trace-dir (or --oracle-source teacher)")
    if args.oracle_validation and "dflash-oracle" not in args.modes:
        raise ValueError("--oracle-validation is for --modes dflash-oracle")
    teacher = args.oracle_source == "teacher"
    if args.oracle_source and not ("dflash-oracle" in args.modes or "dflash-teacher-control" in args.modes or collect):
        raise ValueError("--oracle-source is for dflash-oracle, dflash-teacher-control or a collect run")
    if "dflash-teacher-control" in args.modes and not teacher:
        raise ValueError("dflash-teacher-control controls the teacher method: use --oracle-source teacher")
    if teacher:
        if collect or args.oracle_trace_dir or args.oracle_validation:
            raise ValueError("--oracle-source teacher takes no trace: drop --oracle-collect-dir, "
                             "--oracle-trace-dir and --oracle-validation")
        if args.prefix_diagnostic_steps:
            raise ValueError("--oracle-source teacher has no prefix diagnostic")
    if collect:
        if args.modes != ["dflash"]:
            raise ValueError("--oracle-collect-dir collects from full-width dflash: use --modes dflash alone "
                             "(the baseline and the replay are separate runs)")
        if args.oracle_trace_dir:
            raise ValueError("collect and replay cannot run in one invocation")
        if args.repeats != 1:
            raise ValueError("a collect run has one repeat")
        if args.prefix_diagnostic_steps:
            raise ValueError("a collect run records whole generations")
    if args.prefix_diagnostic_steps and "ar" in args.modes:
        raise ValueError("--prefix-diagnostic-steps times the DFlash verify phases; AR has none")
    if not split and not collect and not args.prefix_diagnostic_steps:
        return None
    from . import oracle  # not imported at all by plain ar/dflash runs
    if args.block_size < 2:
        raise ValueError("oracle cutoffs and split verify need --block-size > 1")
    if (split or collect) and args.gdn_rollback != "prefix":
        raise ValueError("split verify and trace collection support --gdn-rollback prefix only")
    uses_labels = "dflash-oracle" in args.modes or "dflash-teacher-control" in args.modes or collect
    section = dict(source=(args.oracle_source or "trace-replay") if uses_labels else None, acquisition_excluded=True,
                   label_definition=oracle.LABEL_DEFINITION, finished_row_policy="computed_and_frozen")
    if teacher:
        section.update(label_definition=oracle.LABEL_DEFINITION.replace(
                           "full-width greedy target", "full-width greedy target of a per-step teacher verify"),
                       timing_policy="per step: device sync, full-width teacher verify, GDN conv restore, device "
                                     "sync; that interval is subtracted from e2e_s, decode_s and the output "
                                     "timestamps (wall_* kept)",
                       commit_policy="the candidate commits its own greedy check on the retained prefix; label "
                                     "disagreements are counted (label_agreement), not forced")
    if split or args.prefix_diagnostic_steps:
        # A diagnostic of the full-width verify also marks the front/back boundary at L_e.
        from transformers import AutoConfig
        from .arch import models, taxonomy

        n = args.layer_cut_n
        if n is None and args.oracle_exit_layer is None:
            n = DEFAULT_LAYER_CUT_N
        from .verify_split import EXECUTION_LAYOUT, exit_layer

        layers = {}
        for key in args.models:
            config = taxonomy.text_config(AutoConfig.from_pretrained(models.resolve(key).target))
            count = config.num_hidden_layers
            layers[key] = dict(num_layers=count, exit_layer=exit_layer(count, n=n, layer=args.oracle_exit_layer))
        section.update(layer_cut_n=n, exit_rule="floor(num_layers / n)" if n else "explicit",
                       exit_layer_requested=args.oracle_exit_layer, layers=layers, execution_layout=EXECUTION_LAYOUT)
    if "dflash-oracle" in args.modes and not teacher:
        root = Path(args.oracle_trace_dir).resolve()
        digest = hashlib.sha256()
        for key in args.models:
            for length in args.context_lengths:
                for batch in args.batch_sizes:
                    path = oracle.trace_path(root, key, length, batch)
                    if not path.exists():
                        raise ValueError(f"no trace for {key} S={length} B={batch}: {path}")
                    digest.update(f"{path.relative_to(root)}:{oracle.file_sha256(path)}\n".encode())
        section.update(trace_dir=str(root), trace_digest=digest.hexdigest(),
                       validation=args.oracle_validation or "strict")
    if collect:
        section.update(collect_dir=str(Path(args.oracle_collect_dir).resolve()))
    return section


def source_hashes():
    source = Path(__file__).parent
    return {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(source.rglob("*.py"))}


def condition_path(root, model, length, batch, mode):
    return Path(root) / model / f"s{length}" / f"b{batch}" / f"{mode}.json"


def load_prompt_manifest(path, length, args):
    """A pinned input manifest (ids, order, seed, expected token hashes), checked against the run."""
    manifest = json.loads(Path(path).read_text())
    if manifest.get("schema") != PROMPT_MANIFEST_SCHEMA:
        raise ValueError(f"{path}: schema {manifest.get('schema')!r}, expected {PROMPT_MANIFEST_SCHEMA!r}")
    for name, mine in (("context_length", length), ("reasoning", args.reasoning)):
        if manifest.get(name) != mine:
            raise ValueError(f"{path}: {name} {manifest.get(name)!r}, this run {mine!r}")
    return manifest


def prepare_prompts(args):
    """Freeze model-specific tokens for shared documents before GPU work."""
    from transformers import AutoTokenizer
    from .arch import models, prompts
    from . import longbench_pro

    tokenizers = {key: AutoTokenizer.from_pretrained(models.resolve(key).target) for key in args.models}
    required = max(args.batch_sizes + [args.documents or 0])
    for length in args.context_lengths:
        paths = {key: Path(args.record_dir) / key / f"prompts_s{length}.json" for key in args.models}
        if args.resume and all(path.exists() for path in paths.values()):
            continue
        bucket = longbench_pro.resolve_buckets("auto", length)[0]
        expected = None
        if args.prompt_ids_from and Path(args.prompt_ids_from).is_file():
            manifest = load_prompt_manifest(args.prompt_ids_from, length, args)
            bucket, expected = manifest["bucket"], manifest.get("expected") or {}
        rows = longbench_pro.load_rows(buckets=[bucket])
        import random
        random.Random(args.seed).shuffle(rows)
        if args.prompt_ids_from:
            if expected is not None:
                wanted = manifest["ids"][:required]
            else:
                source = next(Path(args.prompt_ids_from).glob(f"*/prompts_s{length}.json"))
                wanted = [r["id"] for r in json.loads(source.read_text())["rows"]][:required]
            if len(wanted) != required:
                raise ValueError(f"{args.prompt_ids_from}: {len(wanted)} document ids, {required} needed")
            by_id = {row["id"]: row for row in rows}
            rows = [by_id[i] for i in wanted]
        renderers = {key: prompts._reasoning_template(tok, args.reasoning)[0] for key, tok in tokenizers.items()}
        fitted = {key: [] for key in args.models}
        for row in rows:
            candidates = {}
            for key, tok in tokenizers.items():
                result = longbench_pro._fit(tok, renderers[key], row,
                    tok.encode(row["context"], add_special_tokens=False), length, args.reasoning == "on")
                if result is None:
                    break
                text, _ = result
                ids = tok.encode(text, add_special_tokens=False)
                short = length - len(ids) > longbench_pro._LENGTH_TOLERANCE
                # A reused document that this tokenizer makes shorter than the
                # request is kept whole: the same document matters more than
                # the last 2% of length. The row records its actual length.
                if abs(len(ids) - length) > longbench_pro._LENGTH_TOLERANCE and not (short and args.prompt_ids_from):
                    break
                candidates[key] = dict(id=row["id"], bucket=bucket, shorter_than_requested=short,
                    task=row["primary_task"], input_ids=ids, actual_tokens=len(ids),
                    token_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
            if len(candidates) == len(tokenizers):
                for key in fitted:
                    fitted[key].append(candidates[key])
            if len(fitted[args.models[0]]) == required:
                break
        if len(fitted[args.models[0]]) != required:
            raise ValueError(f"{bucket}: need {required} shared documents reaching {length} tokens; found {len(fitted[args.models[0]])}")
        for key in args.models if expected is not None else ():
            # The manifest pins tokens as well as ids: a tokenizer or template change is an error, not a new input.
            pinned = [row["token_sha256"] for row in expected.get(key, [])][:required]
            if pinned and [row["token_sha256"] for row in fitted[key]] != pinned:
                row = next(i for i, (a, b) in enumerate(zip(fitted[key], pinned)) if a["token_sha256"] != b)
                raise ValueError(f"{key}: document {row} tokenizes differently from {args.prompt_ids_from}")
        for key, path in paths.items():
            write_json(path, dict(model=key, requested_tokens=length, rows=fitted[key]))
        print(f"prompts: S={length}, {required} distinct shared {bucket} documents", flush=True)


def condition_metrics(record):
    """Rates and step figures of one condition record: (columns, first repeat's results, its steps).

    One result per document group and repeat. Sums run over the groups of a
    repeat, so a rate is total tokens over total time, not a mean of per-group
    rates; step and acceptance figures use the first repeat.
    """
    row = {}
    results = record.get("results", []) if record.get("status") == "complete" else []
    repeats = {}
    for r in results:
        repeats.setdefault(r.get("repeat", 0), []).append(r)
    first = next(iter(repeats.values()), [])
    totals = {name: [sum(r[name] for r in group) for group in repeats.values()
                     if all(r.get(name) is not None for r in group)]
              for name in ("e2e_s", "prefill_s", "decode_s", "committed_output_tokens", "decode_committed_output_tokens")}
    for name in ("e2e_s", "prefill_s", "decode_s", "committed_output_tokens"):
        row[name] = statistics.median(totals[name]) if totals[name] else None
    for name, tokens, seconds in (("output_tok_s", "committed_output_tokens", "e2e_s"),
                                  ("decode_tok_s", "decode_committed_output_tokens", "decode_s")):
        rates = [t / s for t, s in zip(totals[tokens], totals[seconds])]
        row[name] = statistics.median(rates) if rates else None
    row["peak_allocated_gib"] = max((sum(r["peak_allocated_bytes"]) / 2**30 for r in results), default=None)
    steps = [s for r in first for s in r.get("steps") or []] or None
    row["steps"] = len(steps) if steps else None
    row["step_ms"] = 1e3 * sum(r["decode_s"] for r in first) / len(steps) if steps else None
    row["committed_per_step"] = sum(sum(s["committed"]) for s in steps) / len(steps) if steps else None
    proposed = sum(sum(s["proposed"]) for s in steps) if steps else 0
    # Accepted drafts over proposed drafts, live rows only; the token the
    # target adds after them is in committed_per_active_row, not here.
    row["acceptance"] = sum(sum(s["accepted"]) for s in steps) / proposed if proposed else None
    row["committed_per_active_row"] = (sum(sum(s["committed"]) for s in steps)
        / sum(sum(s["active_rows"]) for s in steps)) if steps else None
    row["tau"] = tau(steps or [])
    row.update(steady_metrics(first))
    return row, first, steps


def tau(steps):
    """Mean of (raw_acceptance + 1) over live row-steps: the inputs a step's verify confirms per live row,
    before EOS/cap clipping. None without raw_acceptance (AR, records before it was kept)."""
    values = [a + 1 for s in steps for a in s.get("raw_acceptance") or [] if a is not None]
    return sum(values) / len(values) if values else None


def steady_slice(result):
    """The steady-state steps of one group: the longest prefix of steps that start with all B rows live
    (the live count only falls, so the slice is contiguous; empty when a row ended at prefill)."""
    batch = len(result["tokens"])
    out = []
    for step in result.get("steps") or []:
        if sum(step["active_rows"]) != batch:
            break
        out.append(step)
    return out


def steady_metrics(groups):
    """Steady-state figures of the first repeat's groups, pooled (sums over groups, then ratios).

    ``steady_decode_s``: from the end of prefill to the last steady step's ``commit_s`` (the decode-time
    clock: teacher, graph captures excluded); ``wall_steady_decode_s`` the same on ``wall_commit_s``.
    None for records without ``commit_s``.
    """
    names = ("steady_steps", "steady_fraction", "steady_empty_groups", "steady_committed_tokens", "steady_decode_s",
             "steady_decode_tok_s", "steady_step_ms", "steady_tau", "wall_steady_decode_s",
             "wall_steady_decode_tok_s", "wall_steady_step_ms", "steady_keep_ratio")
    out = dict.fromkeys(names)
    if not groups or any("commit_s" not in s for r in groups for s in r.get("steps") or []):
        return out
    slices = [(r, steady_slice(r)) for r in groups]
    chosen = [s for _, part in slices for s in part]
    total = sum(len(r.get("steps") or []) for r in groups)
    seconds = sum(part[-1]["commit_s"] - r["prefill_s"] for r, part in slices if part)
    tokens = sum(sum(s["committed"]) for s in chosen)
    out.update(steady_steps=len(chosen), steady_fraction=len(chosen) / total if total else None,
               steady_empty_groups=sum(not part for _, part in slices), steady_committed_tokens=tokens,
               steady_decode_s=seconds if chosen else None,
               steady_decode_tok_s=tokens / seconds if chosen and seconds > 0 else None,
               steady_step_ms=1e3 * seconds / len(chosen) if chosen else None, steady_tau=tau(chosen))
    if chosen and all("wall_commit_s" in s for s in chosen):
        wall = sum(part[-1]["wall_commit_s"] - r["prefill_s"] for r, part in slices if part)
        out.update(wall_steady_decode_s=wall, wall_steady_decode_tok_s=tokens / wall if wall > 0 else None,
                   wall_steady_step_ms=1e3 * wall / len(chosen))
    if chosen and "dcut_keep_lens" in chosen[0]:
        from .dcut import keep_ratio
        out["steady_keep_ratio"] = keep_ratio(chosen)
    return out


def summarize(root, plan):
    # Oracle/split plans get extra columns; other record directories keep the
    # summary they always had.
    oracle_plan = bool(plan.get("oracle")) or any(c["mode"] in SPLIT_MODES for c in plan["conditions"])
    experiment = plan.get("experiment")
    rows = []
    outputs = {}
    documents = []
    for condition in plan["conditions"]:
        c = condition
        path = condition_path(root, c["model"], c["context_length"], c["batch_size"], c["mode"])
        record = json.loads(path.read_text()) if path.exists() else {}
        row = {**c, "status": record.get("status", "pending")}
        metrics, first, steps = condition_metrics(record)
        row.update(metrics)
        if first and "tokens" in first[0]:
            outputs[(c["model"], c["context_length"], c["batch_size"], c["mode"])] = (
                [tokens for r in first for tokens in r["tokens"]], record.get("prompt_hashes"))
        mine = document_rows(c, record, first) if c["mode"] != "ar" else []
        documents.extend(mine)
        row["documents"] = len(mine) or None
        for name in ("acceptance", "acceptance_early"):
            values = [d[name] for d in mine if d[name] is not None]
            row[f"{name}_doc_mean"] = statistics.mean(values) if values else None
            row[f"{name}_doc_median"] = statistics.median(values) if values else None
        row["error"] = record.get("error")
        if oracle_plan:
            row.update(oracle_columns(record, first, steps))
        if experiment:
            row.update(experiment_columns(record, first, steps))
            row.update(baseline_columns(root, plan, c, record, row))
            if experiment["mode"] == "dcut":
                row.update(dcut_columns(record, first, steps, row))
        if (plan.get("comparison") or {}).get("ar_dir"):
            row.update(ar_columns(root, plan, c, record, row))
        rows.append(row)
    baselines = {(r["model"], r["context_length"], r["batch_size"]): r
                 for r in rows if r["mode"] == "ar" and r["status"] == "complete"}
    for row in rows:
        baseline = baselines.get((row["model"], row["context_length"], row["batch_size"]))
        for metric in ("output_tok_s", "decode_tok_s"):
            row[f"{metric}_ratio_vs_ar"] = (
                row[metric] / baseline[metric]
                if baseline and baseline[metric] and row[metric] is not None else None)
        # speedup = token gain per step / cost per step; the product below
        # is decode_tok_s_ratio_vs_ar exactly.
        paired = baseline and baseline["steps"] and row["steps"]
        row["token_gain_vs_ar"] = row["committed_per_step"] / baseline["committed_per_step"] if paired else None
        row["step_cost_vs_ar"] = row["step_ms"] / baseline["step_ms"] if paired else None
    if oracle_plan:
        full = {(r["model"], r["context_length"], r["batch_size"]): r
                for r in rows if r["mode"] == "dflash" and r["status"] == "complete"}
        for row in rows:
            reference = full.get((row["model"], row["context_length"], row["batch_size"]))
            paired = reference and reference["steps"] and row["steps"] and row["status"] == "complete"
            row["decode_tok_s_ratio_vs_dflash"] = (row["decode_tok_s"] / reference["decode_tok_s"]
                if paired and reference["decode_tok_s"] and row["decode_tok_s"] else None)
            row["token_gain_vs_dflash"] = row["committed_per_step"] / reference["committed_per_step"] if paired else None
            row["step_cost_vs_dflash"] = row["step_ms"] / reference["step_ms"] if paired else None
    with (Path(root) / "summary.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (Path(root) / "document_acceptance.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=DOCUMENT_FIELDS)
        writer.writeheader()
        writer.writerows(documents)
    acceptance_table(root, rows)
    steady_table(root, rows, plan)
    if oracle_plan:
        oracle_table(root, rows, plan)
    if experiment:
        experiment_table(root, rows, plan)
    counts = {s: sum(r["status"] == s for r in rows) for s in {r["status"] for r in rows}}
    write_json(Path(root) / "status.json", dict(counts=counts, total=len(rows)))
    comparisons = []
    for (model, length, batch, mode), (tokens, hashes) in outputs.items():
        baseline = outputs.get((model, length, batch, "ar"))
        if mode != "dflash" or baseline is None:
            continue
        reference, reference_hashes = baseline
        mismatches = []
        for row, (actual, expected) in enumerate(zip(tokens, reference)):
            first = next((i for i, (a, e) in enumerate(zip(actual, expected)) if a != e), None)
            if first is None and len(actual) != len(expected):
                first = min(len(actual), len(expected))
            if first is not None:
                mismatches.append(dict(row=row, first_difference_output_index=first,
                    ar_output_tokens=len(expected), dflash_output_tokens=len(actual)))
        comparisons.append(dict(model=model, context_length=length, batch_size=batch,
            prompt_hashes_equal=hashes == reference_hashes,
            output_tokens_equal=tokens == reference,
            matching_rows=sum(a == e for a, e in zip(tokens, reference)),
            mismatches=mismatches))
    if oracle_plan:
        # Split and oracle runs against full-width DFlash (an exact replay has
        # identical tokens) and against AR.
        for (model, length, batch, mode), (tokens, hashes) in outputs.items():
            if mode not in SPLIT_MODES:
                continue
            for reference_mode in ("dflash", "ar"):
                baseline = outputs.get((model, length, batch, reference_mode))
                if baseline is None:
                    continue
                reference, reference_hashes = baseline
                comparisons.append(dict(model=model, context_length=length, batch_size=batch, mode=mode,
                    reference_mode=reference_mode, prompt_hashes_equal=hashes == reference_hashes,
                    output_tokens_equal=tokens == reference,
                    matching_rows=sum(a == e for a, e in zip(tokens, reference))))
    write_json(Path(root) / "output_comparison.json", comparisons)
    return counts


def oracle_columns(record, first, steps):
    """Workload and validation columns of an oracle/split plan, from the first repeat."""
    out = dict(measurement_kind=record.get("measurement_kind"),
               oracle_mismatch=(record.get("oracle_mismatch") or {}).get("kind"),
               oracle_label_artifact_hash=record.get("oracle_label_artifact_hash"),
               trace_load_s=record.get("trace_load_s"),
               offline_collection_wall_s=(record.get("oracle_collect") or {}).get("offline_collection_wall_s"),
               oracle_exit_layer=first[0].get("oracle_exit_layer") if first else None,
               target_num_layers=first[0].get("target_num_layers") if first else None)
    split = [s for s in steps or [] if "back_layer_token_work" in s]
    front = sum(s["front_layer_token_work"] for s in split)
    back = sum(s["back_layer_token_work"] for s in split)
    full_back = sum(s["full_back_layer_token_work"] for s in split)
    live = sum(sum(s["active_rows"]) for s in split)
    out.update(
        back_token_ratio=back / full_back if full_back else None,
        layer_token_work_ratio=(front + back) / (front + full_back) if full_back else None,
        retained_inputs_per_active_row=sum(s["back_logical_tokens"] for s in split) / live if live else None,
        finished_row_tokens_per_step=sum(s["finished_row_tokens"] for s in split) / len(split) if split else None,
        gdn_conv_padded_tokens_per_step=sum(s["gdn_conv_padded_tokens"] for s in split) / len(split) if split else None,
        wide_attention_padded_tokens_per_step=(sum(s["wide_attention_padded_tokens"] for s in split) / len(split)
                                               if split else None),
        moe_back_small_steps=sum(s["moe_back_path"] == "small" for s in split) if split else None,
        moe_front_small_steps=sum(s["moe_front_path"] == "small" for s in split) if split else None,
        oracle_lookup_ms_per_step=(1e3 * sum(s.get("oracle_lookup_s", 0) for s in steps) / len(steps)
                                   if steps and "oracle_lookup_s" in steps[0] else None),
        oracle_validation_ms_per_step=(1e3 * sum(s.get("oracle_validation_s", 0) for s in steps) / len(steps)
                                       if steps and "oracle_validation_s" in steps[0] else None))
    taught = [r for r in first if "oracle_teacher_excluded_s" in r]
    labels = {k: sum(r["label_agreement_counts"][k] for r in taught) for k in ("equal", "shorter", "past", "longer")}
    total = sum(labels.values())
    out.update(
        oracle_teacher_excluded_s=sum(r["oracle_teacher_excluded_s"] for r in taught) if taught else None,
        wall_decode_s=sum(r["wall_decode_s"] for r in taught) if taught else None,
        **{f"label_{k}_fraction": (v / total if total else None) if taught else None for k, v in labels.items()})
    phased = [s["phase_s"] for s in steps or [] if "phase_s" in s][1:]
    for name in PHASES:
        values = [p[name] for p in phased if name in p]
        out[f"phase_ms_{name}"] = 1e3 * statistics.mean(values) if values else None
    return out


LABELS = ("equal", "shorter", "past", "longer")
# Plan entries a separate baseline run must share with an oracle/hardcut run.
BASELINE_PLAN_KEYS = ("max_new_tokens", "block_size", "reasoning", "output_policy", "seed", "num_gpus", "rope_scaling",
                      "rope_factor", "gdn_rollback", "documents", "moe_dispatch", "attention_backend",
                      "flash_num_splits", "prefill_policy", "static_finished_rows", "scheduler", "evict_buckets")
BASELINE_MANIFEST_KEYS = ("dtype", "device_map_applied", "fastpath")


def experiment_columns(record, first, steps):
    """Oracle/hardcut columns, from the first repeat pooled over its document groups.

    ``decode_s``/``step_ms`` exclude the teacher (and the audit), ``wall_*``
    keep them. The workload columns are ``oracle.aggregate_workload`` over
    every step of every group: sum, mean, min, max, and steps over budget.
    """
    from .oracle import aggregate_workload
    first = first or []
    head = first[0] if first else {}
    wall = sum(r.get("wall_decode_s", r["decode_s"]) for r in first) if first else None
    tokens = sum(r["decode_committed_output_tokens"] for r in first) if first else None
    taught = [r for r in first if "oracle_teacher_excluded_s" in r]
    labels = {k: sum(r["label_agreement_counts"][k] for r in taught) for k in LABELS}
    total = sum(labels.values())

    def summed(name):
        return sum(r[name] for r in taught) if taught else None
    out = dict(measurement_kind=record.get("measurement_kind"), accept_policy=head.get("accept_policy"),
               token_budget=head.get("token_budget"), verify_width=head.get("verify_width"),
               layer_cut_n=head.get("layer_cut_n"), oracle_exit_layer=head.get("oracle_exit_layer"),
               target_num_layers=head.get("target_num_layers"),
               wall_decode_s=wall, wall_decode_tok_s=tokens / wall if wall else None,
               wall_step_ms=1e3 * wall / len(steps) if wall and steps else None,
               oracle_teacher_excluded_s=summed("oracle_teacher_excluded_s"),
               oracle_teacher_forward_s=summed("oracle_teacher_forward_s"),
               oracle_restore_s=summed("oracle_restore_s"), oracle_audit_s=summed("oracle_audit_s"),
               **{f"label_{k}_fraction": (v / total if total else None) if taught else None for k, v in labels.items()})
    from .fastpath import MOE_PATHS
    observed = [r["moe_dispatch_observed"] for r in first if r.get("moe_dispatch_observed")]
    for part in ("candidate", "teacher"):
        for path in MOE_PATHS:
            values = [o[part]["observed"].get(path, 0) for o in observed if o.get(part)]
            out[f"moe_{part}_{path}_calls"] = sum(values) if values else None
    out.update(aggregate_workload(steps or []))
    return out


def dcut_columns(record, first, steps, row):
    """D-cut figures of the first repeat pooled over its groups (ORACLE_HARDCUT.md, D-cut).

    keep ratio: the PR's sum over live rows of (keep + 1) / (n + 1); calibration: the selector's expected
    accepted drafts (the chosen candidate's prefix score) against the drafts the verify accepted on live
    rows (raw_acceptance); cut-limited: live row-steps that kept fewer than n drafts and accepted them all.
    """
    from .dcut import keep_ratio
    steps = [s for s in steps or [] if "dcut_keep_lens" in s]
    live = sum(s["dcut_bs"] for s in steps)
    choices = {}
    for s in steps:
        if s["dcut_chosen"] is not None:
            counts = choices.setdefault(s["dcut_bs"], [0] * len(s["dcut_candidates"]))
            counts[s["dcut_chosen"]] += 1
    # The fixed prefix (--dcut prefix:K) predicts nothing.
    predicted = (sum(s["dcut_predicted_accepted"] for s in steps)
                 if all(s["dcut_predicted_accepted"] is not None for s in steps) else None)
    actual = sum(a for s in steps for a in s["raw_acceptance"] if a is not None)
    table = next((r.get("dcut_cost_table") for r in first or [] if r.get("dcut_cost_table")), None)
    gpu = [s["dcut_select_gpu_ms"] for s in steps if s["dcut_select_gpu_ms"] is not None]
    return dict(
        dcut_policy=(first[0].get("dcut") or {}).get("policy") if first else None,
        dcut_keep_ratio=keep_ratio(steps), dcut_steady_keep_ratio=row.get("steady_keep_ratio"),
        dcut_choice_distribution=json.dumps({str(k): v for k, v in sorted(choices.items())}) if choices else None,
        dcut_fallback_steps=sum(s["dcut_fallback"] for s in steps) if steps else None,
        dcut_predicted_accepted_sum=predicted if steps else None, dcut_actual_accepted_sum=actual if steps else None,
        dcut_calibration=predicted / actual if steps and actual and predicted is not None else None,
        dcut_cut_limited_fraction=sum(s["dcut_cut_limited_rows"] for s in steps) / live if live else None,
        dcut_select_ms_per_step=1e3 * sum(s["dcut_select_s"] for s in steps) / len(steps) if steps else None,
        dcut_select_gpu_ms_per_step=sum(gpu) / len(gpu) if gpu else None,
        dcut_profile_s=table["seconds"] if table else None,
        dcut_cost_table_ms=json.dumps({str(k): [round(c, 3) for c in v] for k, v in table["costs_by_bs"].items()})
        if table else None)


def reference_record(root, plan, condition, record, *, directory, mode, label, graphs_must_match):
    """A separate run's record for ``condition`` (``mode`` in the plan of ``directory``) and every reason it
    cannot serve as the reference. The AR reference shows its graph flag and MoE override instead of
    requiring them equal (``graphs_must_match`` False; ``moe_dispatch`` compared without ``ar_override``)."""
    if not directory:
        return None, None, [f"no --{label}-dir given"]
    directory = Path(directory)
    try:
        base = json.loads((directory / "plan.json").read_text())
    except (OSError, ValueError) as exc:
        return None, None, [f"{label} plan.json unreadable ({exc.__class__.__name__})"]
    reasons = []
    model, length, batch = condition["model"], condition["context_length"], condition["batch_size"]
    if mode not in base.get("modes", []):
        reasons.append(f"{label} plan has no {mode} mode")
    for name, value in (("models", model), ("context_lengths", length), ("batch_sizes", batch)):
        if value not in base.get(name, []):
            reasons.append(f"{label} plan {name} lacks {value}")
    for key in BASELINE_PLAN_KEYS:
        theirs, mine = base.get(key), plan.get(key)
        if key == "moe_dispatch" and not graphs_must_match:
            theirs, mine = ({k: v for k, v in (d or {}).items() if k != "ar_override"} for d in (theirs, mine))
        if theirs != mine:
            reasons.append(f"{key}: {label} {theirs!r}, this run {mine!r}")
    if base.get("draft_device", 0) != plan.get("draft_device", 0):
        reasons.append("draft_device differs")
    if base.get("target_gpus") != plan.get("target_gpus"):
        reasons.append("target_gpus differs")
    if base.get("first_draft", "batched") != plan.get("first_draft", "batched"):
        reasons.append("first_draft differs")
    if graphs_must_match and verify_graphs_for(base, model) != verify_graphs_for(plan, model):
        reasons.append(f"verify graphs: {label} {verify_graphs_for(base, model)}, this run "
                       f"{verify_graphs_for(plan, model)}")
    mine, theirs = plan.get("source_sha256", {}), base.get("source_sha256", {})
    changed = sorted(n for n in set(mine) | set(theirs)
                     if Path(n).name not in BASELINE_EXEMPT_SOURCES and mine.get(n) != theirs.get(n))
    if changed:
        reasons.append(f"{label}-path sources differ: {', '.join(changed)}")
    path = condition_path(directory, model, length, batch, mode)
    reference = json.loads(path.read_text()) if path.exists() else {}
    if reference.get("status") != "complete":
        reasons.append(f"{label} condition {reference.get('status', 'missing')}")
    elif record.get("prompt_hashes") is not None and (
            (reference.get("prompt_hashes"), reference.get("prompt_ids")) != (record.get("prompt_hashes"), record.get("prompt_ids"))):
        reasons.append(f"{label} documents differ (ids or token hashes)")
    ours, theirs = Path(root) / model / f"manifest_{condition['mode']}.json", directory / model / f"manifest_{mode}.json"
    if not theirs.exists():
        reasons.append(f"{label} manifest_{mode}.json missing")
    elif ours.exists():
        a, b = (json.loads(p.read_text())["target"]["target"] for p in (ours, theirs))
        reasons += [f"target {key} differs" for key in BASELINE_MANIFEST_KEYS if a.get(key) != b.get(key)]
    return reference, base, reasons


def baseline_reference(root, plan, condition, record):
    """The separate full-width DFlash record for ``condition``, and every reason it cannot serve as the baseline."""
    baseline, _, reasons = reference_record(root, plan, condition, record,
                                            directory=(plan.get("comparison") or {}).get("baseline_dir"),
                                            mode="dflash", label="baseline", graphs_must_match=True)
    return baseline, reasons


def ar_columns(root, plan, condition, record, row):
    """Ratios against the separate AR run of ``--ar-dir`` (every mode of the bundle), or why none is computed.

    ``speedup_vs_ar`` divides decode tok/s (prefill excluded; an oracle run's also excludes its teacher, the
    wall ratio keeps it), ``output_speedup_vs_ar`` output tok/s (prefill included; the PR's metric),
    ``steady_speedup_vs_ar`` the steady-state decode tok/s. The AR run's per-model graph flag and MoE
    override are listed, not required equal.
    """
    names = ("ar_decode_tok_s", "ar_output_tok_s", "ar_steps", "ar_step_ms", "ar_steady_steps",
             "ar_steady_decode_tok_s", "speedup_vs_ar", "output_speedup_vs_ar", "steady_speedup_vs_ar",
             "wall_speedup_vs_ar", "wall_steady_speedup_vs_ar", "ar_output_rows_equal", "ar_verify_graphs",
             "ar_moe_override")
    out = dict.fromkeys(names)
    directory = (plan.get("comparison") or {}).get("ar_dir")
    reference, base, reasons = reference_record(root, plan, condition, record, directory=directory, mode="ar",
                                                label="ar", graphs_must_match=False)
    if base is not None:
        out.update(ar_verify_graphs=verify_graphs_for(base, condition["model"], "ar"),
                   ar_moe_override=(base.get("moe_dispatch") or {}).get("ar_override"))
    if row["status"] != "complete":
        reasons = [f"this condition {row['status']}"] + reasons
    out.update(ar_dir=directory, ar_used=not reasons, ar_reason="; ".join(reasons) or None)
    if reasons:
        return out
    ar, first, _ = condition_metrics(reference)
    out.update(ar_decode_tok_s=ar["decode_tok_s"], ar_output_tok_s=ar["output_tok_s"], ar_steps=ar["steps"],
               ar_step_ms=ar["step_ms"], ar_steady_steps=ar["steady_steps"],
               ar_steady_decode_tok_s=ar["steady_decode_tok_s"])

    def ratio(mine, theirs):
        return mine / theirs if mine is not None and theirs else None
    out.update(speedup_vs_ar=ratio(row["decode_tok_s"], ar["decode_tok_s"]),
               output_speedup_vs_ar=ratio(row["output_tok_s"], ar["output_tok_s"]),
               steady_speedup_vs_ar=ratio(row.get("steady_decode_tok_s"), ar["steady_decode_tok_s"]),
               wall_speedup_vs_ar=ratio(row.get("wall_decode_tok_s"), ar["decode_tok_s"]),
               wall_steady_speedup_vs_ar=ratio(row.get("wall_steady_decode_tok_s"), ar["steady_decode_tok_s"]))
    ours = [t for r in condition_metrics(record)[1] for t in r.get("tokens", [])]
    theirs = [t for r in first for t in r.get("tokens", [])]
    out["ar_output_rows_equal"] = f"{sum(a == b for a, b in zip(ours, theirs))}/{len(theirs)}"
    return out


def baseline_columns(root, plan, condition, record, row):
    """Ratios against the separate full-width DFlash baseline, or the reason none is computed.

    Both decode rates exclude prefill; ours also excludes the oracle
    acquisition (its wall rate keeps it). Steps, step time and committed
    tokens are given next to the ratio: the two runs may take different
    generation paths.
    """
    names = ("baseline_decode_tok_s", "baseline_step_ms", "baseline_steps", "baseline_committed_output_tokens",
             "decode_tok_s_ratio_vs_baseline", "wall_decode_tok_s_ratio_vs_baseline", "token_gain_vs_baseline",
             "step_cost_vs_baseline", "wall_step_cost_vs_baseline", "baseline_output_rows_equal",
             "baseline_steady_steps", "baseline_steady_decode_tok_s", "steady_decode_tok_s_ratio_vs_baseline",
             "wall_steady_decode_tok_s_ratio_vs_baseline", "baseline_tau", "baseline_steady_tau", "tau_retention",
             "steady_tau_retention")
    out = dict.fromkeys(names)
    baseline, reasons = baseline_reference(root, plan, condition, record)
    if row["status"] != "complete":
        reasons = [f"this condition {row['status']}"] + reasons
    out.update(baseline_dir=(plan.get("comparison") or {}).get("baseline_dir"),
               baseline_used=not reasons, baseline_reason="; ".join(reasons) or None)
    if reasons:
        return out
    reference, first, _ = condition_metrics(baseline)
    out.update(baseline_decode_tok_s=reference["decode_tok_s"], baseline_step_ms=reference["step_ms"],
               baseline_steps=reference["steps"], baseline_committed_output_tokens=reference["committed_output_tokens"])
    if reference["decode_tok_s"] and row["decode_tok_s"]:
        out["decode_tok_s_ratio_vs_baseline"] = row["decode_tok_s"] / reference["decode_tok_s"]
    if reference["decode_tok_s"] and row.get("wall_decode_tok_s"):
        out["wall_decode_tok_s_ratio_vs_baseline"] = row["wall_decode_tok_s"] / reference["decode_tok_s"]
    if reference["steps"] and row["steps"]:
        out.update(token_gain_vs_baseline=row["committed_per_step"] / reference["committed_per_step"],
                   step_cost_vs_baseline=row["step_ms"] / reference["step_ms"],
                   wall_step_cost_vs_baseline=(row["wall_step_ms"] / reference["step_ms"]
                                               if row.get("wall_step_ms") else None))
    ours = [t for r in condition_metrics(record)[1] for t in r.get("tokens", [])]
    theirs = [t for r in first for t in r.get("tokens", [])]
    out["baseline_output_rows_equal"] = f"{sum(a == b for a, b in zip(ours, theirs))}/{len(theirs)}"

    def ratio(mine, base):
        return mine / base if mine is not None and base else None
    out.update(baseline_steady_steps=reference["steady_steps"],
               baseline_steady_decode_tok_s=reference["steady_decode_tok_s"],
               steady_decode_tok_s_ratio_vs_baseline=ratio(row.get("steady_decode_tok_s"),
                                                           reference["steady_decode_tok_s"]),
               wall_steady_decode_tok_s_ratio_vs_baseline=ratio(row.get("wall_steady_decode_tok_s"),
                                                                reference["steady_decode_tok_s"]),
               baseline_tau=reference["tau"], baseline_steady_tau=reference["steady_tau"],
               tau_retention=ratio(row.get("tau"), reference["tau"]),
               steady_tau_retention=ratio(row.get("steady_tau"), reference["steady_tau"]))
    return out


def experiment_table(root, rows, plan):
    """``experiment_comparison.md``: the oracle/hardcut run next to its separate baseline, and the workload."""
    def cell(value, form):
        return "-" if value is None or value == "" else form.format(value)
    e = plan["experiment"]
    moe = plan.get("moe_dispatch") or {}
    oracle_mode = e["mode"] in ORACLE_EXPERIMENT_MODES
    packed = oracle_mode or e["mode"] == "dcut"
    dcut = e.get("dcut") or {}
    title = (f" ({e['accept_policy']})" if oracle_mode else f" ({dcut['policy']})" if dcut else "")
    lines = [f"# {e['mode']}" + title, "",
        f"B={e['batch_size']}, {e['documents']} documents in {e['groups']} groups, draft {e['draft_width']}, "
        f"token budget {e['token_budget']} ({e['token_budget_role']}). MoE: {moe.get('large_kernel', 'grouped_mm')} "
        f"when {moe.get('large_path', moe.get('grouped_mm', '-'))}. Finished rows: {e['finished_row_policy']}, "
        f"{e.get('finished_row_width', e['draft_block_size'])} input(s) per row"
        + (" in the packed layers." if packed else "."), ""]
    graphs = plan.get("verify_graphs")
    if graphs:
        on = [k for k, v in graphs["models"].items() if v]
        lines += [f"Verify (--verify-graphs {graphs['setting']}): every verify layer by CUDA graphs for "
                  f"{', '.join(on) or 'no model'}, eager for the others"
                  + (" (packed suffix on the static path)" if packed else "")
                  + ". Graph captures are excluded from step time like the teacher; the baseline must match per "
                  "model.", ""]
    else:
        lines += ["Verify: eager (no --verify-graphs).", ""]
    if oracle_mode:
        lines += ["Oracle-assisted: each step's cutoff comes from a full-width teacher verify; its time is excluded "
                  "from decode tok/s and step ms (wall keeps it). Not a deployable end-to-end speedup. "
                  + ("force-oracle commits the teacher's labels: an oracle-assumption figure, not lossless. "
                     if e["accept_policy"] == "force-oracle" else ""), ""]
    if dcut and dcut["policy"] == "learned":
        lines += [f"D-cut learned (agent_reco recommendation 2): the drafter-only survival model "
                  f"{dcut['learned']['params']} keeps the global top-N of its survival on the live rows at the step "
                  f"cost a + b * tokens = {dcut['learned']['cost']}; the PR's packed verify, no cost table, no "
                  "oracle, no teacher.", ""]
    elif dcut and str(dcut["policy"]).startswith("prefix:"):
        lines += [f"Fixed prefix ({dcut['policy']}): {dcut['keep_lens']}; packed from the first decoder layer, no "
                  "detector, no oracle, no teacher.", ""]
    elif dcut:
        lines += [f"D-cut: vLLM PR #47131 at {dcut['pr_commit'][:12]}, policy {dcut['policy']}; per step the drafter's "
                  "own log-probabilities on the live rows pick the kept drafts (score without the bonus token, 3/4 "
                  "fallback, PR quirks kept); no oracle, no teacher. The cost table (2048-token context, 3 warmups + "
                  "5 timed dummy steps per profiled size and candidate) is built once per model before the warmup "
                  "group and is in no timed interval.", ""]
    lines += ["Ratios are against the separate full-width DFlash run of --baseline-dir and only when it shares the "
              "documents, B, context, EOS policy, dtype, placement, MoE threshold and baseline-path sources; "
              "otherwise the reason is listed. G = committed tokens per step, C = step time, both relative to it.", "",
              "| model | S | status | steps | step ms (wall) | committed | decode tok/s (wall) | acceptance "
              "| vs baseline | G | C | baseline rows equal | baseline | vs AR (wall) | AR |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| " + " | ".join([r["model"], str(r["context_length"]), r["status"], cell(r["steps"], "{}"),
            f'{cell(r["step_ms"], "{:.1f}")} ({cell(r.get("wall_step_ms"), "{:.1f}")})',
            cell(r["committed_output_tokens"], "{}"),
            f'{cell(r["decode_tok_s"], "{:.1f}")} ({cell(r.get("wall_decode_tok_s"), "{:.1f}")})',
            cell(r["acceptance"], "{:.1%}"), cell(r.get("decode_tok_s_ratio_vs_baseline"), "{:.3f}x"),
            cell(r.get("token_gain_vs_baseline"), "{:.3f}"), cell(r.get("step_cost_vs_baseline"), "{:.3f}"),
            cell(r.get("baseline_output_rows_equal"), "{}"),
            "used" if r.get("baseline_used") else f'not used: {r.get("baseline_reason")}',
            f'{cell(r.get("speedup_vs_ar"), "{:.2f}x")} ({cell(r.get("wall_speedup_vs_ar"), "{:.2f}x")})',
            ar_cell(r)]) + " |")
    lines += ["", "## Steady state (decode steps that start with all B rows live)", "",
              "Steady slice: the longest prefix of decode steps with every row live; it sits at the start of decode "
              "(~8-9k context) and its length differs by mode and generation path. tau = mean(raw_acceptance + 1) "
              "over live row-steps; retention = this run's tau over the baseline's.", "",
              "| model | steady steps (share) | steady step ms (wall) | steady decode tok/s (wall) | tau / steady tau "
              "| tau retention / steady | steady vs baseline (wall) | steady vs AR (wall) |",
              "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| " + " | ".join([r["model"],
            f'{cell(r.get("steady_steps"), "{}")} ({cell(r.get("steady_fraction"), "{:.0%}")})',
            f'{cell(r.get("steady_step_ms"), "{:.1f}")} ({cell(r.get("wall_steady_step_ms"), "{:.1f}")})',
            f'{cell(r.get("steady_decode_tok_s"), "{:.1f}")} ({cell(r.get("wall_steady_decode_tok_s"), "{:.1f}")})',
            f'{cell(r.get("tau"), "{:.2f}")} / {cell(r.get("steady_tau"), "{:.2f}")}',
            f'{cell(r.get("tau_retention"), "{:.1%}")} / {cell(r.get("steady_tau_retention"), "{:.1%}")}',
            f'{cell(r.get("steady_decode_tok_s_ratio_vs_baseline"), "{:.3f}x")} '
            f'({cell(r.get("wall_steady_decode_tok_s_ratio_vs_baseline"), "{:.3f}x")})',
            f'{cell(r.get("steady_speedup_vs_ar"), "{:.2f}x")} ({cell(r.get("wall_steady_speedup_vs_ar"), "{:.2f}x")})'])
            + " |")
    if dcut:
        lines += ["", "## D-cut", "",
                  "keep ratio = sum over live rows of (keep + 1) / (n + 1) (the PR's statistic); predicted = the "
                  "chosen candidate's prefix score (expected accepted drafts), actual = accepted drafts of the "
                  "verify on live rows; cut-limited = live row-steps that kept fewer than n drafts and accepted all "
                  "of them. PR #47131 reports a tau retention of 92% on average (85-97%) at concurrency 32 on H20 "
                  "under auto: listed for reference, not a target (other batch, hardware and scheduling).", "",
                  "| model | keep ratio / steady | tau retention / steady (PR ref. 92%, 85-97%) | predicted / actual "
                  "accepted | cut-limited | select ms/step (GPU ms) | fallback steps | cost table s | choices by |U| |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            lines.append("| " + " | ".join([r["model"],
                f'{cell(r.get("dcut_keep_ratio"), "{:.3f}")} / {cell(r.get("dcut_steady_keep_ratio"), "{:.3f}")}',
                f'{cell(r.get("tau_retention"), "{:.1%}")} / {cell(r.get("steady_tau_retention"), "{:.1%}")}',
                f'{cell(r.get("dcut_predicted_accepted_sum"), "{:.0f}")} / {cell(r.get("dcut_actual_accepted_sum"), "{}")}'
                f' ({cell(r.get("dcut_calibration"), "{:.3f}")})',
                cell(r.get("dcut_cut_limited_fraction"), "{:.1%}"),
                f'{cell(r.get("dcut_select_ms_per_step"), "{:.2f}")} ({cell(r.get("dcut_select_gpu_ms_per_step"), "{:.2f}")})',
                cell(r.get("dcut_fallback_steps"), "{}"), cell(r.get("dcut_profile_s"), "{:.1f}"),
                cell(r.get("dcut_choice_distribution"), "{}")]) + " |")
        from .dcut import keep_counts
        for r in rows:
            table = json.loads(r["dcut_cost_table_ms"]) if r.get("dcut_cost_table_ms") else None
            if not table:
                continue
            lines += ["", f"### Cost table: {r['model']} (ms per dummy step; T = bs + keep)", "",
                      "| bs | k=1/4 | k=2/4 | k=3/4 | k=4/4 |", "|---|---|---|---|---|"]
            counts = keep_counts(max(int(k) for k in table), dcut["num_draft_tokens"], "cpu").tolist()
            for bs, costs in sorted(table.items(), key=lambda item: int(item[0])):
                lines.append(f"| {bs} | " + " | ".join(f"T={int(bs) + keep}: {cost:.2f}"
                                                        for keep, cost in zip(counts[int(bs)], costs)) + " |")

    def stat(r, name):
        if r.get(f"{name}_mean") is None:
            return "-"
        over = r.get(f"{name}_steps_over_budget")
        return (f'{r[f"{name}_mean"]:.1f} [{r[f"{name}_min"]}, {r[f"{name}_max"]}]'
                + (f", {over} over" if over is not None else ""))
    rooms = (["room_from_accepted_drafts", "room_from_active_inputs"] if oracle_mode else []) + (
        ["room_front_physical_inputs", "room_suffix_physical_inputs"] if e["mode"] == "oracle-layer-cut"
        else ["room_from_physical_inputs"])
    lines += ["", f"## Workload per step: mean [min, max], steps over budget (budget {e['token_budget']}; signed rooms, "
              "negative = excess). Token-layer work is input positions x decoder layers, not FLOPs.", "",
              "| model | " + " | ".join(rooms) + " | finished-row inputs | token-layer work / full width "
              "| teacher token-layer work |",
              "|---|" + "---|" * (len(rooms) + 3)]
    for r in rows:
        work, full = r.get("token_layer_work_sum"), r.get("full_width_token_layer_work_sum")
        lines.append("| " + " | ".join([r["model"]] + [stat(r, name) for name in rooms]
            + [stat(r, "finished_row_input_tokens"), cell(work / full if work is not None and full else None, "{:.3f}"),
               cell(r.get("teacher_token_layer_work_sum"), "{}")]) + " |")
    (Path(root) / "experiment_comparison.md").write_text("\n".join(lines) + "\n")


def ar_cell(r):
    """The vs-AR reference of a summary row: used (with the AR run's graph flag and MoE override) or why not."""
    if "ar_used" not in r:
        return "-"
    if not r["ar_used"]:
        return f'not used: {r["ar_reason"]}'
    return (f'used (graphs {"on" if r["ar_verify_graphs"] else "off"}'
            + (f', MoE {r["ar_moe_override"]}' if r.get("ar_moe_override") else "") + ")")


def steady_table(root, rows, plan):
    """``steady_state.md``: every condition's full run next to its steady-state slice, with the ratios to the
    separate baseline (experiment plans) and AR run (``--ar-dir``) where the plan has them."""
    def cell(value, form):
        return "-" if value is None or value == "" else form.format(value)
    lines = ["# Full run and steady state", "",
             "Steady state: the longest prefix of decode steps that start with all B rows live (a static batch keeps "
             "finished rows; the slice sits at the start of decode, ~8-9k context, and its length differs by mode "
             "and generation path; empty when a row ended at prefill). steady decode s runs from the end of prefill "
             "to the last steady step's commit_s, with the decode-time exclusions (teacher, graph captures). tau = "
             "mean(raw_acceptance + 1) over live row-steps (DFlash modes). Ratios: decode tok/s over the reference's "
             "(vs AR: --ar-dir; vs baseline: --baseline-dir); wall in parentheses where the run excludes a teacher "
             "or captures.", "",
             "| model | S | B | mode | status | steps | steady steps (share) | step ms / steady | decode tok/s / steady "
             "| tau / steady | vs baseline / steady | vs AR / steady (wall) | output vs AR | AR rows equal | AR |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| " + " | ".join([r["model"], str(r["context_length"]), str(r["batch_size"]), r["mode"],
            r["status"], cell(r["steps"], "{}"),
            f'{cell(r.get("steady_steps"), "{}")} ({cell(r.get("steady_fraction"), "{:.0%}")})',
            f'{cell(r["step_ms"], "{:.1f}")} / {cell(r.get("steady_step_ms"), "{:.1f}")}',
            f'{cell(r["decode_tok_s"], "{:.1f}")} / {cell(r.get("steady_decode_tok_s"), "{:.1f}")}',
            f'{cell(r.get("tau"), "{:.2f}")} / {cell(r.get("steady_tau"), "{:.2f}")}',
            f'{cell(r.get("decode_tok_s_ratio_vs_baseline"), "{:.3f}x")} / '
            f'{cell(r.get("steady_decode_tok_s_ratio_vs_baseline"), "{:.3f}x")}',
            f'{cell(r.get("speedup_vs_ar"), "{:.2f}x")} / {cell(r.get("steady_speedup_vs_ar"), "{:.2f}x")} '
            f'({cell(r.get("wall_speedup_vs_ar"), "{:.2f}x")} / {cell(r.get("wall_steady_speedup_vs_ar"), "{:.2f}x")})',
            cell(r.get("output_speedup_vs_ar"), "{:.2f}x"), cell(r.get("ar_output_rows_equal"), "{}"), ar_cell(r)])
            + " |")
    (Path(root) / "steady_state.md").write_text("\n".join(lines) + "\n")


# Prefix diagnostic phases (StepTimer marks), in step order. The first step
# is excluded from the means: it carries the prompt-sized first draft.
PHASES = ("oracle_lookup", "draft", "prepare", "front_forward", "compact", "back_forward", "final_head",
          "target_verify", "sampling", "commit", "feature_repack")


def oracle_table(root, rows, plan):
    """Full-width DFlash, split control and oracle replay side by side, per model/S/B."""
    def cell(value, form):
        return "-" if value is None else form.format(value)
    teacher = (plan.get("oracle") or {}).get("source") == "teacher"
    source = ("a full-width teacher verify of each step's own block (method B)" if teacher
              else "a separately collected full-width DFlash trace")
    teacher_note = (" The teacher runs between device syncs and its time (teacher s) is subtracted from decode_s; "
                    "dflash-teacher-control (teacher + full-width split verify) measures what that timing method "
                    "adds. label = is the share of live row-steps whose own greedy check gives the teacher's label; "
                    "the rest are counted, not forced, so outputs may differ from dflash at BF16 near ties."
                    if teacher else "")
    lines = ["# Oracle cutoff comparison (oracle-assisted)", "",
        f"Oracle cutoffs come from {source}; their acquisition cost is "
        "excluded, and no predictor is involved. dflash-split runs the same split executor with every row at full "
        "width. G / C are token gain and step cost relative to full-width dflash at the same batch size. "
        "back tokens = suffix layer-token work over the full-width suffix work. Invalid (oracle_mismatch) "
        "conditions are listed with their status and no rates." + teacher_note, "",
        "| model | S | B | mode | kind | status | decode tok/s | vs AR | vs dflash | G | C | step ms "
        "| back tokens | retained/row | " + ("label = | teacher s |" if teacher else "lookup+check ms/step |"),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|" + ("---|---|" if teacher else "---|")]
    for r in rows:
        valid = r["status"] == "complete"
        lines.append("| " + " | ".join([r["model"], str(r["context_length"]), str(r["batch_size"]), r["mode"],
            r.get("measurement_kind") or ("baseline" if r["mode"] in ("ar", "dflash") else "-"),
            r["status"] + (f' ({r["oracle_mismatch"]})' if r.get("oracle_mismatch") else ""),
            cell(r["decode_tok_s"] if valid else None, "{:.1f}"),
            cell(r["decode_tok_s_ratio_vs_ar"] if valid else None, "{:.2f}x"),
            cell(r["decode_tok_s_ratio_vs_dflash"] if valid else None, "{:.3f}x"),
            cell(r["token_gain_vs_dflash"] if valid else None, "{:.3f}"),
            cell(r["step_cost_vs_dflash"] if valid else None, "{:.3f}"),
            cell(r["step_ms"] if valid else None, "{:.1f}"),
            cell(r["back_token_ratio"], "{:.3f}"), cell(r["retained_inputs_per_active_row"], "{:.2f}")]
            + ([cell(r.get("label_equal_fraction"), "{:.4f}"), cell(r.get("oracle_teacher_excluded_s"), "{:.1f}")]
               if teacher else
               [cell(None if r["oracle_lookup_ms_per_step"] is None else
                     r["oracle_lookup_ms_per_step"] + (r["oracle_validation_ms_per_step"] or 0), "{:.3f}")])) + " |")
    if plan.get("prefix_diagnostic_steps"):
        names = [n for n in PHASES if any(r.get(f"phase_ms_{n}") is not None for r in rows)]
        lines += ["", f"## Prefix diagnostic: mean ms per step (steps 2-{plan['prefix_diagnostic_steps']}, "
                  "device sync at every mark; not the performance figure)", "",
                  "| model | S | B | mode | " + " | ".join(names) + " |",
                  "|---|---|---|---|" + "---|" * len(names)]
        for r in rows:
            lines.append("| " + " | ".join([r["model"], str(r["context_length"]), str(r["batch_size"]), r["mode"]]
                         + [cell(r.get(f"phase_ms_{n}"), "{:.2f}") for n in names]) + " |")
    (Path(root) / "oracle_comparison.md").write_text("\n".join(lines) + "\n")


DOCUMENT_FIELDS = ("model", "context_length", "batch_size", "group", "row", "document", "document_id",
                   "output_tokens", "steps", "acceptance", "acceptance_early")


def document_rows(condition, record, groups):
    """Acceptance of each document on its own, in document order across the groups."""
    ids = record.get("prompt_ids") or []
    rows = []
    for index, result in enumerate(groups):
        steps = result.get("steps") or []
        for r, tokens in enumerate(result.get("tokens", [])):
            live = [s for s in steps if s["active_rows"][r]]
            # A step is early when it starts before the row has EARLY_OUTPUT_TOKENS.
            early = [s for s in live if s["output_lengths"][r] - s["kept"][r] < EARLY_OUTPUT_TOKENS]
            def ratio(chosen):
                proposed = sum(s["proposed"][r] for s in chosen)
                return sum(s["accepted"][r] for s in chosen) / proposed if proposed else None
            document = len(rows)
            rows.append(dict(model=condition["model"], context_length=condition["context_length"],
                batch_size=condition["batch_size"], group=result.get("group", index), row=r, document=document,
                document_id=ids[document] if document < len(ids) else None,
                output_tokens=len(tokens), steps=len(live), acceptance=ratio(live), acceptance_early=ratio(early)))
    return rows


def acceptance_table(root, rows):
    """Acceptance next to speedup for every DFlash condition, rewritten with the summary."""
    def cell(value, form):
        return "-" if value is None else form.format(value)
    lines = ["# Acceptance vs speedup", "",
        "speedup = decode tok/s over AR at the same batch = token gain / step cost. "
        "acceptance = accepted / proposed drafts on live rows; tokens/row-step adds the target's own token. "
        "Finished rows stay in the batch, so token gain is below tokens/row-step once rows end. "
        "With --documents every figure covers all groups of the batch size: rates are total tokens over total time. "
        "The per-document columns weight each document once (mean / median); early = steps starting in a "
        f"document's first {EARLY_OUTPUT_TOKENS} output tokens.", "",
        "| model | S | B | status | docs | acceptance | per-doc mean / median | early per-doc mean / median "
        "| tokens/row-step | token gain | step cost | speedup | DFlash step ms | AR step ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    baselines = {(r["model"], r["context_length"], r["batch_size"]): r for r in rows if r["mode"] == "ar"}
    for r in rows:
        if r["mode"] != "dflash":
            continue
        ar = baselines.get((r["model"], r["context_length"], r["batch_size"]), {})
        status = r["status"] if ar.get("status", "complete") == "complete" else f'{r["status"]} (AR {ar["status"]})'
        lines.append("| " + " | ".join([r["model"], str(r["context_length"]), str(r["batch_size"]), status,
            cell(r["documents"], "{}"), cell(r["acceptance"], "{:.1%}"),
            f'{cell(r["acceptance_doc_mean"], "{:.1%}")} / {cell(r["acceptance_doc_median"], "{:.1%}")}',
            f'{cell(r["acceptance_early_doc_mean"], "{:.1%}")} / {cell(r["acceptance_early_doc_median"], "{:.1%}")}',
            cell(r["committed_per_active_row"], "{:.2f}"),
            cell(r["token_gain_vs_ar"], "{:.2f}"), cell(r["step_cost_vs_ar"], "{:.2f}"),
            cell(r["decode_tok_s_ratio_vs_ar"], "{:.2f}x"), cell(r["step_ms"], "{:.1f}"),
            cell(ar.get("step_ms"), "{:.1f}")]) + " |")
    (Path(root) / "acceptance_speedup.md").write_text("\n".join(lines) + "\n")


def worker(args):
    import torch
    from .arch import backend, env, loader, models
    from .benchmark import stop_token_ids
    from .batch import BatchEngine, sync
    from . import fastpath

    key, mode = args.worker
    if torch.cuda.device_count() < args.num_gpus:
        raise RuntimeError(f"need {args.num_gpus} visible GPUs, found {torch.cuda.device_count()}")
    pair = models.resolve(key)
    if args.draft_model:
        import dataclasses
        pair = dataclasses.replace(pair, draft=args.draft_model)
    # Before the target loads: every expert call of this process (prefill, AR, verify, teacher) decides by it.
    fastpath.set_max_dense_pairs(args.moe_max_dense_pairs)
    fastpath.set_moe_large_kernel(args.moe_large_kernel)
    torch.manual_seed(args.seed)
    rope = None if args.rope_scaling == "none" else dict(rope_type="yarn",
        factor=args.rope_factor, needed_positions=max(args.context_lengths) + args.max_new_tokens)
    target, target_report = loader.load_target(pair.target, devices=list(range(args.target_gpus or args.num_gpus)),
                                               rope=rope)
    draft, draft_report = (loader.load_draft(pair.draft, device=args.draft_device, rope=rope)
                           if mode != "ar" else (None, {}))
    if draft is not None and args.draft_model:
        # The verify block is anchor + drafts: native DSpark drafts block_size tokens, the
        # DFlash layout block_size - 1.
        drafts = draft.block_size if getattr(draft, "sample_from_anchor", False) else draft.block_size - 1
        if args.block_size != drafts + 1 and not args.draft_width_untrained:
            raise ValueError(f"--block-size {args.block_size}: {pair.draft} drafts {drafts} tokens, verify width "
                             f"{drafts + 1} (--draft-width-untrained to verify another width)")
        draft_report["verify_width_trained"] = drafts + 1
        draft_report["verify_width_run"] = args.block_size
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(pair.target)
    eos_ids = stop_token_ids(target, tokenizer)
    section = args.oracle or {}
    experiment = args.experiment or {}
    collect = mode == "dflash" and args.oracle_collect_dir is not None
    diagnostic = args.prefix_diagnostic_steps
    split = mode in SPLIT_MODES
    oracle_mode = mode in ORACLE_EXPERIMENT_MODES
    split_verify = split or oracle_mode or mode in ("dcut", *CUT_MODES)
    # The baseline AR/DFlash runs keep dflash.batch.BatchEngine; only collect,
    # split, oracle, oracle/hardcut/dcut and diagnostic runs use the oracle engine.
    oracle_engine = split or collect or bool(diagnostic) or mode in EXPERIMENT_MODES
    # resolve_verify_graphs admits ar, dflash and the oracle/hardcut/dcut modes only.
    graphs = mode in VERIFY_GRAPH_MODES and verify_graphs_for(dict(verify_graphs=args.verify_graphs_plan), key, mode)
    override = ar_override(args) if mode == "ar" else None
    if oracle_engine:
        from . import oracle
        layers = (experiment or section).get("layers") or {}
        exit_layer = layers.get(key, {}).get("exit_layer")
        engine = oracle.OracleBatchEngine(target, draft, eos_ids=eos_ids, gdn_rollback=args.gdn_rollback,
                                          exit_layer=exit_layer, pack_from_first_layer=mode in PACKED_MODES,
                                          verify_graphs=graphs, scheduler=args.scheduler,
                                          evict_buckets=args.evict_bucket_sizes)
        if layers and engine.config.num_hidden_layers != layers[key]["num_layers"]:
            raise RuntimeError(f"planned {layers[key]['num_layers']} layers, the loaded target has "
                               f"{engine.config.num_hidden_layers}")
        mismatch_error = oracle.OracleMismatch
    else:
        engine = BatchEngine(target, draft, eos_ids=eos_ids, gdn_rollback=args.gdn_rollback, verify_graphs=graphs,
                             ar_moe_path=override, scheduler=args.scheduler, evict_buckets=args.evict_bucket_sizes)
        mismatch_error = ()
    engine.first_draft = args.first_draft
    moe_dispatch = fastpath.moe_dispatch_policy()
    if mode == "ar" and args.ar_moe_path:
        moe_dispatch["ar_override"] = override
    selector = dcut_profile = cutter = None
    if mode in CUT_MODES:
        from . import early_cut
        from .model import _output_head
        cut = experiment["early_cut"]
        # The detector runs where the front's output is: the card of layer L_e - 1 (the hook at L_e sees it before
        # it moves). At a card boundary (Qwen3-8B on 3 cards, L_e = 12) the boundary layer's card would pull the
        # graph-captured front output across cards mid-forward, which ended in an illegal memory access after an
        # eviction (B = 32); off a boundary both cards are the same.
        boundary = next(engine.executor.layers[cut["layer"] - 1].parameters()).device
        if mode == "probe":
            cutter = early_cut.ProbeCutter(cut["params"], boundary, args.draft_device,
                                           stats_impl=cut.get("drafter_stats", "torch"),
                                           rule=cut.get("cut_rule", "theta"), cost=cut.get("cost"))
        elif mode == "policy":
            cutter = early_cut.PolicyCutter(cut["params"], boundary, decode=cut.get("decode", "argmax"))
        else:
            cutter = early_cut.FaserCutter(cut["layer"], cut["k"], engine.executor.norm, _output_head(target))
        if cutter.layer != engine.executor.exit_layer:
            raise RuntimeError(f"detector layer {cutter.layer}, executor L_e {engine.executor.exit_layer}")
    if mode == "dcut":
        # PR #47131 builds its table at server start: here once per model worker, before the warmup group,
        # outside every timed interval.
        from . import dcut
        from .model import _output_head
        policy, max_bs = experiment["dcut"]["policy"], args.batch_sizes[0]
        costs = None
        model_cost = experiment["dcut"].get("cost_model")
        if model_cost is not None:
            costs = dcut.linear_cost_table(max_bs, args.block_size - 1, model_cost["a"], model_cost["b"])
            print(f"dcut cost model a + b * tokens: {model_cost} (no profiled table)", flush=True)
        elif policy == "auto":
            dcut_profile = dcut.profile_cost_table(engine, max_bs, block_size=args.block_size, seed=args.seed,
                                                   log=lambda line: print(line, flush=True))
            if dcut_profile["batch_sizes"] != experiment["dcut"]["profile"]["batch_sizes"]:
                raise RuntimeError(f"profiled sizes {dcut_profile['batch_sizes']}, planned "
                                   f"{experiment['dcut']['profile']['batch_sizes']}")
            costs = dcut_profile["costs_by_bs"]
            print(f"dcut cost table: {dcut_profile['seconds']:.1f} s", flush=True)
        head_device = _output_head(target).weight.device
        learned = None
        if policy == "learned":
            spec = experiment["dcut"]["learned"]
            learned = dcut.LearnedSurvival(spec["params"], spec["cost"], head_device)
        selector = dcut.Selector(policy, args.block_size - 1, head_device, max_bs=max_bs, costs_by_bs=costs,
                                 learned=learned)
    # Analytic helpers only (the baseline's forward is untouched by this import).
    from .oracle import moe_calls as oracle_moe_calls, moe_layout as target_moe_layout
    moe_layout = target_moe_layout(target, engine.config)
    dest = Path(args.record_dir) / key
    manifest = dict(environment=env.manifest(), backend=backend.describe(target), target=target_report,
                    draft=draft_report, source_sha256=source_hashes(), command=sys.argv,
                    moe_dispatch=moe_dispatch)
    if mode == "dcut":
        manifest["dcut_cost_table"] = dcut_profile
    if oracle_engine:
        manifest.update(oracle=section or None, experiment=experiment or None,
                        split_executor=engine.executor.describe() if engine.executor else None)
    write_json(dest / f"manifest_{mode}.json", manifest)
    block = args.block_size if mode != "ar" else 1
    teacher = ((section.get("source") == "teacher" and mode in ("dflash-oracle", "dflash-teacher-control"))
               or oracle_mode)
    validation = section.get("validation") if mode == "dflash-oracle" and not teacher else None
    if mode in EXPERIMENT_MODES:
        kind = experiment["measurement_kind"]
    elif diagnostic:
        kind = "prefix_diagnostic"
    elif collect:
        kind = "oracle_collect"
    elif mode == "dflash-split":
        kind = "split_control"
    elif mode == "dflash-teacher-control":
        kind = "teacher_control"
    elif teacher:
        kind = "oracle_teacher_performance"
    elif mode == "dflash-oracle":
        kind = f"oracle_replay_{'audit' if validation == 'strict' else 'performance'}"
    else:
        kind = None
    identity_cache = {}

    def identity(length, batch):
        """What a trace must share with the run that replays it."""
        import transformers
        if "fixed" not in identity_cache:
            from . import oracle
            identity_cache["fixed"] = dict(
                model=key, block_size=args.block_size, max_new_tokens=args.max_new_tokens,
                output_policy=args.output_policy, reasoning=args.reasoning, seed=args.seed, documents=args.documents,
                rope_scaling=args.rope_scaling, rope_factor=args.rope_factor, eos_ids=eos_ids,
                num_gpus=args.num_gpus, draft_device=args.draft_device, gdn_rollback=args.gdn_rollback,
                target_gpus=args.target_gpus or args.num_gpus,
                target_model=pair.target, draft_model=pair.draft,
                target_config_sha256=oracle.config_sha256(target.config),
                draft_config_sha256=oracle.config_sha256(draft.config),
                target_weights=oracle.weight_fingerprint(pair.target),
                draft_weights=oracle.weight_fingerprint(pair.draft),
                dtype=str(next(target.parameters()).dtype),
                device_map=target_report["target"].get("device_map_applied"),
                fastpath=target_report["target"].get("fastpath"), kernel_backend=backend.describe(target),
                attention_backend="flash_paged", flash_num_splits=1,
                gpu_names=[torch.cuda.get_device_name(i) for i in range(args.num_gpus)],
                torch=torch.__version__, transformers=transformers.__version__,
                target_num_layers=engine.config.num_hidden_layers, source_sha256=source_hashes())
        return dict(identity_cache["fixed"], context_length=length, batch_size=batch)

    failures = False
    for length in args.context_lengths:
        frozen = json.loads((dest / f"prompts_s{length}.json").read_text())["rows"]
        for batch in args.batch_sizes:
            path = condition_path(args.record_dir, key, length, batch, mode)
            if args.resume and path.exists() and json.loads(path.read_text()).get("status") == "complete":
                continue
            print(f"START {key} {mode} S={length} B={batch}", flush=True)
            rows = frozen[:args.documents or batch]
            if len(rows) != (args.documents or batch):
                raise ValueError("not enough frozen prompts")
            for row in rows:
                if hashlib.sha256(json.dumps(row["input_ids"]).encode()).hexdigest() != row["token_sha256"]:
                    raise ValueError("frozen prompt hash mismatch")
            # admit: one run of every document through B slots (run(): rows=batch).
            groups = ([rows] if args.scheduler == "admit" else
                      [rows[i:i + batch] for i in range(0, len(rows), batch)])
            record = dict(model=key, mode=mode, context_length=length, batch_size=batch,
                prompt_ids=[r["id"] for r in rows], prompt_hashes=[r["token_sha256"] for r in rows],
                status="running", results=[], memory_note="sum of per-device allocator peaks; not simultaneous aggregate peak")
            if kind:
                record["measurement_kind"] = kind
            write_json(path, record)
            trace = None
            trace_groups = []
            try:
                if mode == "dflash-oracle" and not teacher:
                    # All trace I/O and checks happen before the first measured forward.
                    from . import oracle
                    trace, artifact, load_s = oracle.load_trace(oracle.trace_path(section["trace_dir"], key, length, batch))
                    different = oracle.compatible(trace["manifest"]["identity"], identity(length, batch))
                    if different:
                        raise ValueError(f"trace does not match this run: {json.dumps(different, default=str)[:2000]}")
                    if [g["prompt_ids"] for g in trace["groups"]] != [[r["id"] for r in m] for m in groups]:
                        raise ValueError("trace document groups differ from this run's groups")
                    record.update(oracle_label_artifact_hash=artifact, trace_load_s=load_s,
                                  oracle_trace=str(oracle.trace_path(section["trace_dir"], key, length, batch)))

                def run(inputs, group, collector=None):
                    natural = args.output_policy == "natural"
                    slots = dict(rows=batch) if args.scheduler == "admit" else {}
                    if not oracle_engine:
                        return engine.run_batch(inputs, args.max_new_tokens, block, natural_eos=natural, **slots)
                    options = dict(natural_eos=natural, phase_sync=bool(diagnostic), max_steps=diagnostic, **slots)
                    if oracle_mode:
                        options.update(verify="split", teacher="cutoff", accept=experiment["accept_policy"],
                                       budget=experiment["token_budget"], audit=experiment["state_audit"],
                                       finished_width=experiment["finished_row_width"])
                    elif mode == "hardcut":
                        options.update(verify="full", verify_width=experiment["verify_width"],
                                       budget=experiment["token_budget"])
                    elif mode == "dcut":
                        options.update(verify="split", dcut=selector, budget=experiment["token_budget"],
                                       finished_width=experiment["finished_row_width"])
                    elif mode in CUT_MODES:
                        options.update(verify="split", cutter=cutter, budget=experiment["token_budget"],
                                       finished_width=experiment["finished_row_width"])
                    elif mode == "dflash":
                        options.update(verify="full", collector=collector)
                    elif mode == "dflash-split":
                        options.update(verify="split")
                    elif teacher:
                        options.update(verify="split", teacher="control" if mode == "dflash-teacher-control" else "cutoff")
                    else:
                        options.update(verify="split", cutoffs=oracle.TraceCursor(trace["groups"][group], block, validation))
                    return engine.run_batch(inputs, args.max_new_tokens, block, **options)

                gc.collect()
                torch.cuda.empty_cache()
                for _ in range(args.warmup):
                    run([torch.tensor(r["input_ids"], dtype=torch.long) for r in groups[0][:batch]], 0)
                for repeat, (group, members) in itertools.product(range(args.repeats), enumerate(groups)):
                    inputs = [torch.tensor(r["input_ids"], dtype=torch.long) for r in members]
                    sync()
                    for device in range(args.num_gpus):
                        torch.cuda.reset_peak_memory_stats(device)
                    fastpath.counters.clear()
                    collector = oracle.TraceCollector() if collect else None
                    result = run(inputs, group, collector)
                    steps = len(result["steps"])
                    prefills = [len(r["input_ids"]) for r in members]
                    if split_verify:
                        wide = check_split_coverage(engine, result, fastpath.counters, draft, prefills)
                        if teacher:
                            check_teacher_coverage(engine, result)
                    else:
                        expected_target = steps * sum(kind != "linear_attention" for kind in engine.config.layer_types)
                        # Each admitted request's drafter context call is one more drafter forward.
                        expected_draft = ((steps + context_calls(result)) * len(draft.config.layer_types)
                                          if draft is not None else 0)
                        # Heads wider than 256 (Gemma-4 full attention) cannot use
                        # the flash kernel; they take the masked in-place path.
                        wide = fastpath.counters.get("attention:masked_paged_target", 0)
                        for role, expected in (("target", expected_target - wide), ("draft", expected_draft)):
                            actual = fastpath.counters.get(f"attention:flash_paged_{role}", 0)
                            if actual != expected:
                                raise RuntimeError(f"{role} flash coverage: expected {expected} calls, observed {actual}")
                        if engine.gdn_rollback in ("prefix", "snapshot"):
                            expected = steps * sum(kind == "linear_attention" for kind in engine.config.layer_types)
                            actual = fastpath.counters.get("gdn:batch_recurrent", 0)
                            if actual != expected:
                                raise RuntimeError(f"GDN kernel coverage: expected {expected} calls, observed {actual}")
                    check_graph_execution(result, graphs)
                    # Every expert call against the dispatch rule at its own T: each prefill, then each
                    # decode forward part (teacher calls are counted apart and checked apart).
                    if mode in EXPERIMENT_MODES:
                        decode = [s["moe_expected_calls"] for s in result["steps"]]
                    elif split_verify or diagnostic:
                        decode = None  # per-part paths: check_split_coverage
                    else:
                        with fastpath.forced_moe_path(override):  # the AR run's explicit exception, if any
                            # Each step at its physical batch (evict shrinks it; static: B rows throughout).
                            decode = [oracle_moe_calls([(s.get("physical_rows", len(members)) * block, moe_layout[0])],
                                                       moe_layout[1]) for s in result["steps"]]
                    moe_observed = None
                    if decode is not None:
                        moe_observed = dict(candidate=check_moe_dispatch(moe_layout, prefills, decode,
                                                                         fastpath.counters, "target"))
                        if teacher:
                            moe_observed["teacher"] = check_moe_dispatch(
                                moe_layout, [], [s["teacher_moe_expected_calls"] for s in result["steps"]],
                                result["teacher_fastpath_counters"], "teacher")
                    if collect:
                        trace_groups.append(dict(group=group, prompt_ids=[r["id"] for r in members],
                                                 offline_collection_wall_s=result["e2e_s"], **result.pop("trace")))
                    result.update(repeat=repeat, group=group, prompt_ids=[r["id"] for r in members],
                        all_decode_attention_flash=wide == 0,
                        output_lengths=[len(tokens) for tokens in result["tokens"]],
                        peak_allocated_bytes=[torch.cuda.max_memory_allocated(i) for i in range(args.num_gpus)],
                        peak_reserved_bytes=[torch.cuda.max_memory_reserved(i) for i in range(args.num_gpus)],
                        fastpath_counters=dict(fastpath.counters))
                    result.update(moe_dispatch=moe_dispatch, moe_layers=moe_layout[0],
                                  moe_top_k=moe_layout[1], moe_dispatch_observed=moe_observed)
                    if oracle_engine:
                        source = section.get("source") if mode == "dflash-oracle" or collect or teacher else None
                        result.update(mode=mode, measurement_kind=kind,
                            oracle_acquisition_excluded=mode in ORACLE_EXPERIMENT_MODES,
                            oracle_source="teacher" if oracle_mode else source,
                            oracle_exit_layer=engine.executor.exit_layer if engine.executor else None,
                            layer_cut_n=(experiment or section).get("layer_cut_n"),
                            target_num_layers=engine.config.num_hidden_layers,
                            oracle_label_artifact_hash=record.get("oracle_label_artifact_hash"),
                            oracle_validation_policy=validation,
                            execution_layout=(engine.executor.describe()["execution_layout"] if split_verify else
                                              experiment.get("execution_layout", "full_block")),
                            finished_row_policy=("computed_and_frozen" if args.scheduler == "static"
                                                 else "evicted"),
                            supported_model_backend=engine.executor.describe() if engine.executor else None)
                    if mode in EXPERIMENT_MODES:
                        result.update(experiment_mode=mode, batch_size=len(members),
                                      draft_block_size=experiment["draft_block_size"],
                                      accept_policy=experiment.get("accept_policy"),
                                      state_audit=experiment.get("state_audit", False),
                                      hardcut_verify_width=experiment.get("verify_width") if mode == "hardcut" else None,
                                      finished_row_width=experiment["finished_row_width"],
                                      hardcut_unused_budget=experiment.get("unused_budget"))
                    if mode == "dcut":
                        result["dcut_cost_table"] = dcut_profile
                    record["results"].append(result)
                    write_json(path, record)
                    print(f"  group {group + 1}/{len(groups)} repeat {repeat}: {result['decode_tok_s']:.2f} decode tok/s", flush=True)
                if collect:
                    trace_file = oracle.trace_path(section["collect_dir"], key, length, batch)
                    payload = dict(schema=oracle.SCHEMA,
                        manifest=dict(identity=identity(length, batch),
                                      label=dict(definition=oracle.LABEL_DEFINITION, decoding="greedy",
                                                 finished_row_policy="computed_and_frozen",
                                                 collected_from="full-width dflash, OracleBatchEngine verify='full'"),
                                      provenance=dict(environment=env.manifest(), record=str(path),
                                                      gpu_uuids=manifest["environment"].get("gpu"))),
                        groups=trace_groups)
                    artifact = oracle.write_trace(trace_file, payload)
                    write_json(trace_file.with_name("manifest.json"), dict(payload["manifest"], artifact_sha256=artifact))
                    record["oracle_collect"] = dict(trace=str(trace_file), artifact_sha256=artifact,
                        offline_collection_wall_s=sum(g["offline_collection_wall_s"] for g in trace_groups),
                        groups=len(trace_groups))
                record["status"] = "complete"
                done = [r for r in record["results"] if r["repeat"] == 0]
                print(f"DONE  {key} {mode} S={length} B={batch}: "
                      f"{sum(r['decode_committed_output_tokens'] for r in done) / sum(r['decode_s'] for r in done):.2f} decode tok/s", flush=True)
            except torch.cuda.OutOfMemoryError as exc:
                record.update(status="oom", error=str(exc))
                print(f"OOM   {key} {mode} S={length} B={batch}", flush=True)
            except mismatch_error as exc:
                # The candidate left the traced trajectory: not an exact replay,
                # so nothing of this condition counts as a performance result.
                record.update(status="oracle_mismatch", error=str(exc), oracle_mismatch=exc.record())
                print(f"MISMATCH {key} {mode} S={length} B={batch}: {exc}", flush=True)
            except Exception as exc:
                record.update(status="failed", error=str(exc), traceback=traceback.format_exc())
                failures = True
                traceback.print_exc()
            write_json(path, record)
            summarize(args.record_dir, make_plan(args))
            gc.collect()
            torch.cuda.empty_cache()
            if record["status"] == "failed":
                # A programming/CUDA failure is not an OOM boundary.
                return 1
    return int(failures)


def check_graph_execution(result, graphs):
    """A planned graph path whose capture failed, or that left steps eager, timed another path: an error."""
    for name in ("verify_execution", "suffix_execution"):
        execution = result.get(name) or {}
        capture_failures = execution.get("capture_failures")
        if capture_failures:
            raise RuntimeError(f"{name}: graph capture failed, the verify ran eagerly: {capture_failures}")
        eager = (execution.get("steps") or {}).get("eager", 0)
        if graphs and eager:
            raise RuntimeError(f"{name}: {eager} steps ran eagerly under a planned graph path")


def context_calls(result):
    """Drafter forwards outside the steps: one per admitted request still live after its prefill, and the
    per-row first calls of the first rows (--first-draft per-row; one more for the buffers' allocation)."""
    return (sum(not a["finished_at_prefill"] for a in result.get("admissions", ()))
            + (result.get("first_draft") or {}).get("fill_draft_calls", 0))


def check_teacher_coverage(engine, result):
    """The teacher is a full-width verify: every attention and GDN layer once per step."""
    steps = len(result["steps"])
    get = result["teacher_fastpath_counters"].get
    types = engine.config.layer_types
    checks = {"teacher attention": (get("attention:flash_paged_target", 0) + get("attention:masked_paged_target", 0),
                                    steps * sum(kind != "linear_attention" for kind in types)),
              "teacher GDN": (get("gdn:batch_recurrent", 0), steps * sum(kind == "linear_attention" for kind in types))}
    for name, (actual, expected) in checks.items():
        if actual != expected:
            raise RuntimeError(f"{name} coverage: expected {expected} calls, observed {actual}")


def check_split_coverage(engine, result, counters, draft, prefills=()):
    """Kernel coverage of a split run: every layer of each part once per step.

    ``prefills``: the token counts of the run's prefills, whose expert calls
    share the counters (a prefill below the MoE threshold takes the small path).
    Returns the number of wide-head (masked SDPA) attention calls.
    """
    steps = len(result["steps"])
    counts = engine.executor.counts()
    get = lambda name: counters.get(name, 0)  # noqa: E731
    checks = {
        "front attention": (get("attention:flash_paged_target") + get("attention:masked_paged_target"),
                            steps * counts["attention"]["front"]),
        "suffix attention": (get("attention:flash_ragged_target") + get("attention:masked_ragged_target"),
                             steps * counts["attention"]["suffix"]),
        "front wide attention": (get("attention:masked_paged_target"), steps * counts["wide_attention"]["front"]),
        "suffix wide attention": (get("attention:masked_ragged_target"), steps * counts["wide_attention"]["suffix"]),
        "draft attention": (get("attention:flash_paged_draft"),
                            (steps + context_calls(result)) * len(draft.config.layer_types)),
        "front GDN": (get("gdn:batch_recurrent"), steps * counts["gdn"]["front"]),
        "suffix GDN": (get("gdn:packed_suffix_recurrent"), steps * counts["gdn"]["suffix"]),
    }
    if counts["moe"]["front"] + counts["moe"]["suffix"]:
        # The fastpath policy decides by token count; the analytic path per step
        # must be the one the counters saw.
        checks["MoE small-batch expert path"] = (
            get("experts:triton") + get("experts:gathered"),
            sum(counts["moe"]["front"] * (s["moe_front_path"] == "small")
                + counts["moe"]["suffix"] * (s["moe_back_path"] == "small") for s in result["steps"])
            + sum(engine.moe_layers for tokens in prefills if engine.executor.moe_path(tokens) == "small"))
    for name, (actual, expected) in checks.items():
        if actual != expected:
            raise RuntimeError(f"{name} coverage: expected {expected} calls, observed {actual}")
    return get("attention:masked_paged_target") + get("attention:masked_ragged_target")


def check_moe_dispatch(layout, prefills, decode, counters, label):
    """Expert calls per path against the dispatch rule at each call's own T; None without routed experts.

    ``layout``: (MoE layers, top-k). ``prefills``: each prefill's token count
    (one call per MoE layer). ``decode``: the expected {path: calls} of every
    decode forward. The has_bias/no-gate/transposed fallback is never expected.
    """
    from .oracle import moe_calls, observed_moe_calls
    layers, top_k = layout
    if not layers:
        return None
    expected = moe_calls([(tokens, layers) for tokens in prefills], top_k)
    for calls in decode:
        for path, count in calls.items():
            expected[path] += count
    expected["fallback"] = 0
    observed = observed_moe_calls(counters)
    if observed != expected:
        raise RuntimeError(f"{label} MoE dispatch: expected {expected} expert calls, observed {observed}")
    return dict(expected=expected, observed=observed)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    args.modes = list(dict.fromkeys(args.modes))
    experiment = any(m in EXPERIMENT_MODES for m in args.modes)
    try:
        args.batch_sizes = batch_sizes(args.batch_sizes or (["16"] if experiment else ["1-32"]))
    except argparse.ArgumentTypeError as exc:
        p.error(str(exc))
    args.context_lengths = sorted(set(args.context_lengths))
    args.models = list(dict.fromkeys(args.models))
    if experiment and args.documents is None:
        args.documents = DEFAULT_EXPERIMENT_DOCUMENTS
    # admit runs every document through B slots as one queue: no groups, so no multiple of B is needed.
    if args.documents and args.scheduler != "admit" and any(args.documents % b for b in args.batch_sizes):
        p.error(f"--documents ({args.documents}) must be a multiple of every batch size {args.batch_sizes}: "
                "never a partial group or a smaller batch")
    if args.warmup < 0:
        p.error("--warmup must be nonnegative")
    if not 0 <= args.draft_device < args.num_gpus:
        p.error("--draft-device must be one of the --num-gpus visible devices")
    if args.target_gpus is not None and args.target_gpus > args.num_gpus:
        p.error("--target-gpus must not exceed --num-gpus")
    if args.rope_factor is not None and (args.rope_factor <= 0 or args.rope_scaling == "none"):
        p.error("--rope-factor needs --rope-scaling yarn and a positive value")
    if args.scheduler != "static" and (set(args.modes) - set(SCHEDULER_MODES) or args.oracle_collect_dir
                                       or args.prefix_diagnostic_steps):
        p.error(f"--scheduler {args.scheduler} covers modes {', '.join(SCHEDULER_MODES)} (no traces or "
                "diagnostics)")
    if args.scheduler == "admit" and not args.documents:
        p.error("--scheduler admit needs --documents (the queue: documents beyond the batch)")
    try:
        args.evict_bucket_sizes = (None if args.evict_buckets == "exact" else
                                   tuple(sorted({positive_int(v) for v in args.evict_buckets.split(",")})))
    except argparse.ArgumentTypeError as exc:
        p.error(f"--evict-buckets: {exc}")
    try:
        resolve_comparison(args)
        args.experiment = resolve_experiment(args)
        args.oracle = None if args.experiment else resolve_oracle(args)
        args.verify_graphs_plan = resolve_verify_graphs(args)
    except ValueError as exc:
        p.error(str(exc))
    if args.worker:
        return worker(args)
    plan = make_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=1))
        return 0
    root = Path(args.record_dir)
    plan_path = root / "plan.json"
    if plan_path.exists():
        if not args.resume:
            p.error("record directory already has a plan: use a new directory, or --resume with the identical plan")
        old = plan_identity(json.loads(plan_path.read_text()))
        new = plan_identity(json.loads(json.dumps(plan, default=str)))
        different = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
        if different:
            # A different mode, accept policy, N, budget, B, threshold, source ... is a different run.
            p.error(f"--resume needs the identical plan; this invocation differs in: {', '.join(different)}")
    root.mkdir(parents=True, exist_ok=True)
    write_json(plan_path, plan)
    summarize(root, plan)
    prepare_prompts(args)
    original = list(sys.argv[1:] if argv is None else argv)
    failed = False
    for model in args.models:
        for mode in args.modes:
            paths = [condition_path(root, model, s, b, mode)
                     for s in args.context_lengths for b in args.batch_sizes]
            if args.resume and all(path.exists() and json.loads(path.read_text()).get("status") == "complete" for path in paths):
                continue
            cmd = [sys.executable, "-u", "-m", "dflash.batch_sweep", *original, "--worker", model, mode]
            log = root / f"{model}_{mode}.log"
            print(f"worker {model} {mode} -> {log}", flush=True)
            with log.open("a") as handle:
                rc = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT).returncode
            failed |= rc != 0
            print(f"worker {model} {mode}: exit={rc}; {summarize(root, plan)}", flush=True)
    counts = summarize(root, plan)
    return int(bool(failed or counts.get("pending", 0) or counts.get("failed", 0) or counts.get("oracle_mismatch", 0)))


if __name__ == "__main__":
    raise SystemExit(main())
