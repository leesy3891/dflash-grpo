"""Oracle-cutoff verify (oracle-assisted; not a deployable predictor).

Measurement method A, three separate runs on the same frozen prompts:

collect
    The full-width DFlash loop records, per step and row, the greedy
    accepted-prefix length before EOS/cap (``raw_acceptance``) together with
    the trajectory identity: active rows, logical lengths, anchor, draft
    block, committed-prefix fingerprint and the committed tokens.
replay (``dflash-oracle``)
    The same loop runs the real drafter; the trace supplies only each row's
    cutoff ``n = raw_acceptance + 1``. The first ``L_e`` target layers process
    the whole block, the rest only the retained prefix (``verify_split``).
    Acceptance and correction come from the logits this run computes. Any
    difference in identity, draft block, acceptance, commit or final output
    raises ``OracleMismatch`` and the run is invalid: the trace is never used
    to force a trajectory and a stale cutoff is never applied silently.
split control (``dflash-split``)
    The same split executor with every width ``q``: the refactor's cost and
    a check that the split path reproduces the full forward.

Method B (``--oracle-source teacher``), one run: after each step's draft a
full-width teacher verify of that block gives each row's cutoff; the GDN conv
windows it advanced are restored (the deferred GDN transaction leaves the
recurrent state alone) and the candidate's split verify follows with those
widths. The candidate commits its own greedy result, so the run follows its
own trajectory and never needs a trace; where BF16 near ties make the
candidate's check disagree with the teacher's label, the step is counted
(``label_agreement``), not forced. The teacher runs between device syncs and
its time is subtracted from ``decode_s`` and the output timestamps
(``wall_decode_s`` keeps the wall clock). ``dflash-teacher-control`` runs the
teacher and a full-width split verify: the timing method's own bias.

Oracle/hardcut comparison (ORACLE_HARDCUT.md), one mode per run:

``oracle-layer-cut``
    The method-B teacher gives ``A_i``; the first ``L_e = floor(L / N)``
    layers process the whole ``[B, q]`` block and the rest each live row's
    ``x[0:A_i + 1]``, packed. Finished rows stay computed_and_frozen with
    ``finished_width`` inputs there (the sweep gives 1: the anchor only).
``oracle-only``
    The same, packed from the first decoder layer (``L_e = 0``).
``hardcut``
    No teacher: the drafter still proposes ``q - 1`` tokens, the target
    verifies ``x[0:budget / B]`` of every row (finished rows included) on all
    layers, so each step's verify is ``budget`` input positions.
``dcut``
    No teacher: vLLM PR #47131's D-cut (``dcut.Selector``) picks each live
    row's kept drafts from the drafter's own log-probabilities and a cost
    table; the target verifies ``x[0:1 + keep]`` of each live row, packed from
    the first layer, finished rows ``finished_width`` inputs (default 1).

For the two oracle modes ``accept='verify'`` commits the candidate's own
greedy check on the retained prefix (as method B); ``accept='force-oracle'``
commits the teacher's ``A_i`` drafts whatever the candidate's logits say, and
takes the correction/bonus and the next features from the candidate forward.
``budget`` adds the per-step token accounting against the nominal budget
(rooms, token-layer work); it never limits an oracle width.

The baseline (``dflash``) and AR runs stay on ``dflash.batch.BatchEngine``.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import time

import torch
from transformers import DynamicCache

from .batch import BatchEngine, DraftCache, TargetCache, per_request, sync
from . import fastpath
from .model import HiddenStateTap, _bound_sliding_layers, _decoder_layers, _output_head, _raw_input_embeddings
from . import batch_gdn
from .verify_split import FINISHED_ROW_POLICY, SplitExecutor, SplitGDNTransaction, StepTimer
from .rect_graphs import RectRunner, execution as graph_execution, step_kind as graph_step_kind

SCHEMA = "dflash.oracle_trace/1"
ORACLE_SOURCES = ("trace-replay", "teacher")
TEACHER_MODES = ("cutoff", "control")
ACCEPT_POLICIES = ("verify", "force-oracle")
VALIDATION_POLICIES = ("strict", "minimal")
TRACE_FILE = "oracle_trace.json.gz"
# Files that do not take part in producing a trace: the candidate-only
# executor and the sweep CLI/summary. Every other source file must match.
REPLAY_ONLY_SOURCES = ("verify_split.py", "batch_sweep.py")
LABEL_DEFINITION = ("raw_acceptance = longest prefix of draft[1:q] equal to the full-width greedy target "
                    "tokens at inputs [0:q-1], before EOS/output-cap clipping; keep n = raw_acceptance + 1 inputs")


class OracleMismatch(RuntimeError):
    """The candidate left the traced trajectory; the run is not an exact replay."""

    def __init__(self, kind, step=None, row=None, detail=None):
        self.kind, self.step, self.row, self.detail = kind, step, row, detail
        super().__init__(f"oracle_mismatch[{kind}] step={step} row={row}: {detail}")

    def record(self):
        return dict(kind=self.kind, step=self.step, row=self.row, detail=self.detail)


def token_hash(ids):
    ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


class Fingerprints:
    """Running sha256 of prompt + committed output tokens, per row."""

    def __init__(self, prompts):
        self.hashers = []
        for prompt in prompts:
            hasher = hashlib.sha256()
            hasher.update(token_hash(prompt).encode())
            self.hashers.append(hasher)
        self.counts = [0] * len(prompts)

    def current(self, tokens):
        result = []
        for row, (hasher, row_tokens) in enumerate(zip(self.hashers, tokens)):
            new = row_tokens[self.counts[row]:]
            if new:
                hasher.update(("," + ",".join(map(str, new))).encode())
                self.counts[row] = len(row_tokens)
            result.append(hasher.copy().hexdigest()[:16])
        return result


class TraceCollector:
    """Labels of one full-width ``run_batch`` (one document group)."""

    def __init__(self):
        self.groups = []

    def begin(self, prompts):
        self.prompt_hashes = [token_hash(p) for p in prompts]
        self.fingerprints = Fingerprints(prompts)
        self.steps = []

    def record(self, *, step, active, lengths, anchor, block, matches, committed, committed_tokens, prefix):
        self.steps.append(dict(
            step=step, active=[int(a) for a in active], lengths=list(lengths), anchor=list(anchor),
            block=block, prefix_fp=prefix,
            raw_acceptance=[m if a else None for m, a in zip(matches, active)],
            keep=[m + 1 if a else None for m, a in zip(matches, active)],
            committed=list(committed), committed_tokens=committed_tokens))

    def finish(self, tokens, kept):
        return dict(prompt_hashes=self.prompt_hashes, steps=self.steps,
                    reference_tokens=[list(t) for t in tokens], reference_kept=[list(k) for k in kept])


class TraceCursor:
    """Replay of one group's trace. A fresh cursor per ``run_batch``.

    ``strict`` adds the per-step prefix fingerprint and committed-token
    checks; ``minimal`` keeps the identity, draft-block and acceptance checks,
    which cost list comparisons on host data the loop already has.
    """

    def __init__(self, group, block_size, validation):
        if validation not in VALIDATION_POLICIES:
            raise ValueError(f"validation must be one of {VALIDATION_POLICIES}")
        self.group = group
        self.steps = group["steps"]
        self.block_size = block_size
        self.strict = validation == "strict"
        self.validation = validation

    def begin(self, prompts):
        hashes = [token_hash(p) for p in prompts]
        if hashes != self.group["prompt_hashes"]:
            raise OracleMismatch("prompt_identity", detail="ordered prompt hashes differ from the trace group")
        self.fingerprints = Fingerprints(prompts) if self.strict else None
        self.current = None

    def lookup(self, step, active, lengths, anchor, tokens):
        if step >= len(self.steps):
            raise OracleMismatch("trace_exhausted", step, detail=f"trace has {len(self.steps)} steps")
        s = self.steps[step]
        if s["step"] != step:
            raise OracleMismatch("step_identity", step, detail=f"trace step {s['step']}")
        for name, mine, theirs in (("active_rows", [int(a) for a in active], s["active"]),
                                   ("logical_lengths", list(lengths), s["lengths"]),
                                   ("anchor", list(anchor), s["anchor"])):
            if mine != theirs:
                row = next(r for r, (x, y) in enumerate(zip(mine, theirs)) if x != y) if len(mine) == len(theirs) else None
                raise OracleMismatch(name, step, row, f"candidate {mine if row is None else mine[row]} "
                                                      f"trace {theirs if row is None else theirs[row]}")
        if self.strict:
            prefix = self.fingerprints.current(tokens)
            if prefix != s["prefix_fp"]:
                row = next(r for r, (x, y) in enumerate(zip(prefix, s["prefix_fp"])) if x != y)
                raise OracleMismatch("committed_prefix", step, row)
        widths = [s["keep"][r] if a else self.block_size for r, a in enumerate(active)]
        self.current = s
        return s["raw_acceptance"], widths

    def check_block(self, step, block):
        if block != self.current["block"]:
            row = next(r for r, (x, y) in enumerate(zip(block, self.current["block"])) if x != y)
            raise OracleMismatch("draft_block", step, row,
                                 f"candidate {block[row]} trace {self.current['block'][row]}")

    def check_acceptance(self, step, row, matches, width, last, following):
        """The candidate's own greedy check on the retained prefix must give the label."""
        label = self.current["raw_acceptance"][row]
        if matches != label:
            raise OracleMismatch("acceptance", step, row, f"candidate accepts {matches} of the {width - 1} "
                                                          f"retained drafts, label {label}")
        if following is not None and last == following:
            raise OracleMismatch("acceptance", step, row, "candidate would accept past the label cutoff")

    def check_commit(self, step, committed_tokens):
        if committed_tokens != self.current["committed_tokens"]:
            row = next(r for r, (x, y) in enumerate(zip(committed_tokens, self.current["committed_tokens"])) if x != y)
            raise OracleMismatch("commit", step, row, f"candidate {committed_tokens[row]} "
                                                      f"trace {self.current['committed_tokens'][row]}")

    def finish(self, tokens, steps):
        if steps != len(self.steps):
            raise OracleMismatch("trace_length", steps, detail=f"candidate ran {steps} steps, trace has {len(self.steps)}")
        reference = self.group["reference_tokens"]
        if [list(t) for t in tokens] != reference:
            row = next(r for r, (x, y) in enumerate(zip(tokens, reference)) if list(x) != y)
            raise OracleMismatch("final_output", steps, row)


def write_trace(path, payload):
    """gzip JSON without name or mtime in the header: the bytes (and the artifact hash) depend on the content only."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(payload, separators=(",", ":"), default=str).encode())
    tmp.replace(path)
    return file_sha256(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_trace(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no oracle trace at {path}")
    started = time.perf_counter()
    artifact = file_sha256(path)
    with gzip.open(path, "rb") as handle:
        payload = json.loads(handle.read())
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {payload.get('schema')!r}, expected {SCHEMA!r}")
    return payload, artifact, time.perf_counter() - started


def trace_path(root, model, length, batch):
    return Path(root) / model / f"s{length}" / f"b{batch}" / TRACE_FILE


def compatible(trace_manifest, current):
    """Fields of the trace manifest that differ from the current run (empty: compatible)."""
    # The trace went through JSON; so does the current identity (tuples, keys).
    current = json.loads(json.dumps(current, default=str))
    differences = {}
    for key, value in current.items():
        theirs = trace_manifest.get(key)
        if key == "source_sha256":
            mine = {k: v for k, v in value.items() if k not in REPLAY_ONLY_SOURCES}
            theirs = {k: v for k, v in (theirs or {}).items() if k not in REPLAY_ONLY_SOURCES}
            if mine != theirs:
                differences[key] = sorted(k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k))
        elif theirs != value:
            differences[key] = dict(trace=theirs, current=value)
    return differences


def weight_fingerprint(model_id):
    """Cheap identity of a checkpoint: config and safetensors index contents, file names and sizes."""
    try:
        from huggingface_hub import snapshot_download
        root = Path(model_id) if Path(model_id).is_dir() else Path(snapshot_download(model_id, local_files_only=True))
    except Exception as exc:  # noqa: BLE001 - recorded, and compared like any other value
        return f"unresolved: {exc.__class__.__name__}"
    digest = hashlib.sha256()
    for path in sorted(root.iterdir()):
        if path.suffix == ".safetensors":
            digest.update(f"{path.name}:{path.stat().st_size}\n".encode())
        elif path.name in ("config.json", "model.safetensors.index.json"):
            digest.update(path.name.encode() + b":" + hashlib.sha256(path.read_bytes()).hexdigest().encode() + b"\n")
    return digest.hexdigest()


def config_sha256(config):
    return hashlib.sha256(config.to_json_string(use_diff=False).encode()).hexdigest()


@dataclass
class TeacherResult:
    """One step's teacher: each row's raw acceptance ``A_i`` and where its time went.

    All three intervals are excluded from the decode time. ``forward_s`` is the
    full-width forward and the acceptance read-back; ``restore_s`` saving and
    restoring the GDN conv windows and clearing the flash metadata (host clock:
    the save is asynchronous, so the split between the two is approximate, the
    sum between the device syncs is exact); ``audit_s`` the optional state check.
    """
    matches: list
    forward_s: float
    restore_s: float
    audit_s: float = 0.0

    @property
    def seconds(self):
        return self.forward_s + self.restore_s + self.audit_s


def moe_layout(target, config):
    """(MoE layer count, top-k) of a target; (0, None) without routed experts."""
    layers = _decoder_layers(target, config.num_hidden_layers)
    count = sum(any(hasattr(m, "gate_up_proj") and hasattr(m, "has_gate") for m in layer.modules())
                for layer in layers)
    top_k = getattr(config, "num_experts_per_tok", None) or getattr(config, "top_k_experts", None)
    return count, (top_k if count else None)


def moe_calls(segments, top_k):
    """Expected expert calls per path; ``segments`` lists (input tokens, MoE layers) of every forward part."""
    calls = dict.fromkeys(fastpath.MOE_PATHS, 0)
    for tokens, layers in segments:
        if layers and top_k:
            calls[fastpath.moe_path(tokens, top_k)] += layers
    return calls


def observed_moe_calls(counters):
    """The fastpath counters as the same paths (the fallback reasons kept apart)."""
    get = lambda name: counters.get(name, 0)  # noqa: E731
    return {"small": get("experts:triton") + get("experts:gathered"),
            "fused": get("experts:fused") + get("experts:fused_cpu_reference"),
            "grouped_mm": get("experts:grouped_mm"), "fallback": get("experts:grouped_mm_fallback")}


def state_digest(cache):
    """Checksums of what a teacher forward must leave as it was (audit only).

    Attention K/V inside each row's stored length (full-attention and
    sliding-window storage), every GDN recurrent and conv state, and the host
    lengths. float64 sum and sum of squares per row and tensor.
    """
    out = {"lengths": (list(cache.lengths), list(cache.write_lengths), list(cache.sliding_lengths),
                       list(cache.sliding_logical))}
    for index, buffers in cache.buffers.items():
        stored = cache.sliding_lengths if cache._window(index) is not None else cache.lengths
        for name, buf in zip(("keys", "values"), buffers):
            rows = []
            for row, n in enumerate(stored):
                part = buf[row, :, :n].double()
                rows.append(torch.stack((part.sum(), (part * part).sum())))
            out[(name, index)] = torch.stack(rows).cpu()
    for index, layer in enumerate(cache.layers):
        for name in ("recurrent_states", "conv_states"):
            tensors = getattr(layer, name, None)
            if tensors and tensors.get(0) is not None:
                flat = tensors[0].double().flatten(1)
                out[(name, index)] = torch.stack((flat.sum(1), (flat * flat).sum(1)), 1).cpu()
    return out


def digest_differences(before, after):
    """Keys whose checksum (or host value) changed."""
    changed = []
    for key, value in before.items():
        other = after.get(key)
        same = (other is not None and torch.equal(value, other)) if torch.is_tensor(value) else value == other
        if not same:
            changed.append(str(key))
    return changed + [str(k) for k in after if k not in before]


ROOM_FIELDS = ("room_from_accepted_drafts", "room_from_active_inputs", "room_from_physical_inputs",
               "room_front_physical_inputs", "room_suffix_physical_inputs")
TOKEN_FIELDS = ("oracle_accepted_draft_tokens", "oracle_retained_active_input_tokens", "front_input_tokens",
                "suffix_input_tokens", "packed_input_tokens", "hardcut_input_tokens", "finished_row_input_tokens",
                "front_finished_row_input_tokens", "candidate_accepted_draft_tokens",
                "committed_accepted_draft_tokens", "committed_output_tokens", "forced_extra_draft_tokens",
                "token_layer_work", "full_width_token_layer_work", "teacher_token_layer_work",
                "moe_kernel_padded_tokens_all_layers")


def budget_workload(*, budget, num_layers, exit_layer, batch, draft_width, widths, active, oracle, candidate,
                    accepted, committed, forced, teacher, moe_padding=0):
    """One step's token accounting against the nominal ``budget`` (ORACLE_HARDCUT.md, workload fields).

    ``exit_layer``: ``L_e`` of a layer cut, 0 when packed from the first layer,
    None for the hardcut (every layer verifies ``widths``). ``widths``: the
    physical inputs per row of the reduced part, finished rows included.
    ``oracle``: the teacher's ``A_i`` per row (None without a teacher). Rooms
    are signed: a negative room is the excess over the budget, never clamped.
    Teacher work is reported apart and is in none of the other fields.
    """
    live = [row for row, a in enumerate(active) if a]
    physical = sum(widths)
    finished = sum(w for w, a in zip(widths, active) if not a)
    out = dict.fromkeys(ROOM_FIELDS + TOKEN_FIELDS)
    out.update(token_budget=budget, num_layers=num_layers, active_row_count=len(live), finished_row_count=batch - len(live),
               finished_row_input_tokens=finished, candidate_accepted_draft_tokens=sum(candidate[r] for r in live),
               committed_accepted_draft_tokens=sum(accepted), committed_output_tokens=sum(committed),
               full_width_token_layer_work=num_layers * batch * draft_width,
               teacher_token_layer_work=num_layers * batch * draft_width if teacher else 0,
               moe_kernel_padded_tokens_all_layers=moe_padding)
    if exit_layer is None:
        out.update(front_layers=None, suffix_layers=None, hardcut_input_tokens=physical,
                   room_from_physical_inputs=budget - physical, token_layer_work=num_layers * physical)
    elif exit_layer == 0:
        out.update(front_layers=0, suffix_layers=num_layers, packed_input_tokens=physical,
                   room_from_physical_inputs=budget - physical, token_layer_work=num_layers * physical)
    else:
        front = batch * draft_width
        out.update(front_layers=exit_layer, suffix_layers=num_layers - exit_layer, front_input_tokens=front,
                   suffix_input_tokens=physical, front_finished_row_input_tokens=draft_width * (batch - len(live)),
                   room_front_physical_inputs=budget - front, room_suffix_physical_inputs=budget - physical,
                   token_layer_work=exit_layer * front + (num_layers - exit_layer) * physical)
    if oracle is not None:
        drafts = sum(oracle[r] for r in live)
        out.update(oracle_accepted_draft_tokens=drafts, oracle_retained_active_input_tokens=drafts + len(live),
                   room_from_accepted_drafts=budget - drafts, room_from_active_inputs=budget - drafts - len(live))
    if forced is not None:
        out["forced_extra_draft_tokens"] = sum(forced[r] for r in live)
    return out


def aggregate_workload(steps):
    """Run figures of the budget fields over ``steps`` (pooled as given): sum, mean, min, max per field,
    and for every room the number of steps over budget (room < 0). A room's total is the sum over steps."""
    rows = [s for s in steps if "token_budget" in s]
    out = dict(workload_steps=len(rows))
    for name in ROOM_FIELDS + TOKEN_FIELDS:
        values = [s[name] for s in rows if s.get(name) is not None]
        stats = dict(sum=sum(values), mean=sum(values) / len(values), min=min(values), max=max(values)) if values else \
            dict.fromkeys(("sum", "mean", "min", "max"))
        out.update({f"{name}_{k}": v for k, v in stats.items()})
        if name in ROOM_FIELDS:
            out[f"{name}_steps_over_budget"] = sum(v < 0 for v in values) if values else None
    return out


class OracleBatchEngine(BatchEngine):
    """``BatchEngine.run_batch`` for DFlash, with the verify variants of this module.

    ``verify='full'`` issues the baseline's forward (used to collect traces,
    as the diagnostic's full-width reference, and with ``verify_width`` for
    the hardcut: the target verifies the first ``verify_width`` inputs of the
    ``block_size`` drafted block). ``'split'`` runs the split executor with all
    widths ``q`` (no ``cutoffs``) or with the traced cutoffs.
    ``teacher='cutoff'`` (split only) takes each step's cutoffs from a
    full-width teacher verify of the step's own block instead of a trace;
    ``teacher='control'`` runs that teacher but keeps every width ``q``.
    ``accept`` ('verify' | 'force-oracle', teacher cutoffs only) chooses what
    is committed; ``budget`` adds the per-step budget accounting; ``audit``
    checksums the cache around every teacher. ``dcut`` (a ``dcut.Selector``
    on the target head's device; split verify packed from the first layer, no
    teacher or trace) takes each step's widths from the D-cut selection on the
    live rows. Only greedy decoding and ``gdn_rollback='prefix'``.

    ``verify_graphs`` runs every verify layer by CUDA graphs: the full verify
    (baseline-shaped, hardcut) and the split verify's front ``[B, q]`` layers
    by ``rect_graphs.RectRunner``, the split verify's packed suffix on the
    static path (``verify_split.SuffixRunner``: padded token counts, one CUDA
    graph per device and count). The teacher stays eager. A graph's capture
    runs between device syncs and, like the teacher, is subtracted from
    ``decode_s`` and the timestamps.
    """

    def __init__(self, target, draft=None, *, exit_layer=None, pack_from_first_layer=False, verify_graphs=False,
                 **kwargs):
        super().__init__(target, draft, verify_graphs=verify_graphs, **kwargs)
        if self.gdn_rollback not in (None, "prefix"):
            raise NotImplementedError(f"oracle/split verify supports gdn_rollback='prefix' only, got {self.gdn_rollback!r}")
        self.executor = (SplitExecutor(target, self.config, exit_layer, pack_from_first_layer=pack_from_first_layer,
                                       graphs=verify_graphs)
                         if exit_layer is not None else None)
        # The split verify's front layers [0, L_e): the full verify's runner covers [0, L).
        self.front = (RectRunner(target, self.config, range(self.executor.exit_layer))
                      if verify_graphs and self.executor is not None and self.executor.exit_layer > 0 else None)
        self.moe_layers, self.top_k = moe_layout(target, self.config)
        self.devices = sorted({p.device.index for p in target.parameters() if p.is_cuda}
                              | ({self.draft_device.index} if self.draft_device.type == "cuda" else set()))
        self.teacher_counters = {}

    def _teacher(self, block, positions, cache, natural_eos, audit=False):
        """Full-width verify of ``block`` for its raw acceptance, leaving the cache as it was.

        What a verify forward changes before its commit: the attention KV past
        the logical lengths (overwritten by the candidate before any read), the
        GDN conv windows (``update_conv_state`` copies in place; restored here)
        and the step's flash metadata (cleared, as ``prepare`` does). The
        deferred prefix transaction leaves the recurrent state as it was.
        ``audit`` checksums the valid KV, the GDN states and the host lengths
        before and after and raises if anything changed. The teacher's kernel
        calls go to ``teacher_counters``, not the coverage counters.
        """
        sync()
        started = time.perf_counter()
        digest = None
        if audit:
            digest = state_digest(cache)
            sync()
        saving = time.perf_counter()
        before = dict(fastpath.counters)
        conv = [(layer.conv_states[0], layer.conv_states[0].clone()) for layer in cache.layers
                if hasattr(layer, "conv_states") and layer.conv_states[0] is not None]
        transaction = (batch_gdn.GDNPrefixTransaction(cache, mode="prefix", deferred=True)
                       if self.gdn_rollback == "prefix" else None)
        forward = time.perf_counter()
        with self.phase("oracle_teacher"):
            with transaction if transaction is not None else nullcontext():
                out = self.target(input_ids=block.to(self.device), position_ids=positions.to(self.device),
                    attention_mask=cache.masks(self.device, self.config.layer_types,
                        getattr(self.config, "sliding_window", None)),
                    past_key_values=cache, use_cache=True)
            posterior = self.choose(out.logits, natural_eos).to(self.draft_device)
            matches = (block[:, 1:] == posterior[:, :-1]).int().cumprod(-1).sum(-1).tolist()
        restoring = time.perf_counter()
        for live, saved in conv:
            live.copy_(saved)
        cache.flash_metadata.clear()
        del out, posterior, transaction, conv
        for name, count in fastpath.counters.items():
            if count != before.get(name, 0):
                self.teacher_counters[name] = self.teacher_counters.get(name, 0) + count - before.get(name, 0)
        fastpath.counters.clear()
        fastpath.counters.update(before)
        sync()
        restored = time.perf_counter()
        # Without the audit the interval before the save is sync overhead: counted with the restore.
        audit_s = saving - started if audit else 0.0
        if audit:
            changed = digest_differences(digest, state_digest(cache))
            if changed:
                raise RuntimeError(f"the teacher forward left the cache changed: {changed[:8]}")
            sync()
            audit_s += time.perf_counter() - restored
        restore_s = (forward - saving) + (restored - restoring) + (0.0 if audit else saving - started)
        return TeacherResult(matches, restoring - forward, restore_s, audit_s)

    @torch.inference_mode()
    def run_batch(self, prompts, max_new_tokens, block_size=16, *, natural_eos=False, verify="full",
                  cutoffs=None, collector=None, phase_sync=False, max_steps=None, teacher=None,
                  accept="verify", verify_width=None, budget=None, audit=False, finished_width=None, dcut=None,
                  rows=None, cutter=None):
        if verify not in ("full", "split"):
            raise ValueError("verify must be 'full' or 'split'")
        if teacher is not None and (teacher not in TEACHER_MODES or verify != "split" or cutoffs is not None
                                    or collector is not None):
            raise ValueError(f"teacher must be one of {TEACHER_MODES}, with the split verify and no trace")
        if accept not in ACCEPT_POLICIES:
            raise ValueError(f"accept must be one of {ACCEPT_POLICIES}")
        if accept == "force-oracle" and teacher != "cutoff":
            raise ValueError("force-oracle commits the teacher's labels: it needs teacher='cutoff'")
        if audit and not teacher:
            raise ValueError("the state audit checks the teacher's restore: it needs a teacher")
        if verify_width is not None and (verify != "full" or teacher or cutoffs is not None or collector is not None
                                         or not 2 <= verify_width <= block_size):
            raise ValueError(f"a hardcut verify width must be in [2, {block_size}], with the full verify, "
                             "no teacher and no trace")
        if dcut is not None:
            # teacher='control' audits the selection (the teacher's A_i recorded, its time excluded).
            if (verify != "split" or teacher not in (None, "control") or cutoffs is not None or collector is not None
                    or self.executor is None or self.executor.exit_layer != 0):
                raise ValueError("D-cut runs the split verify packed from the first layer, without teacher cutoffs "
                                 "or trace (teacher='control' audits it)")
            if dcut.n != block_size - 1:
                raise ValueError(f"the D-cut selector has {dcut.n} drafts per row, the block {block_size - 1}")
            if dcut.device != _output_head(self.target).weight.device:
                raise ValueError("the D-cut selector runs on the device of the drafter's logits (the target head)")
            finished_width = 1 if finished_width is None else finished_width
        if cutter is not None:
            # An early cut (dflash.early_cut): the widths come from the front's own output, mid-forward.
            # teacher='control' with a cutter is an audit: the teacher's A_i is recorded next to the detector's
            # widths (the true lost / waste of each step), its time excluded; the widths stay the detector's.
            if (verify != "split" or teacher not in (None, "control") or cutoffs is not None or collector is not None
                    or dcut is not None or self.executor is None or self.executor.exit_layer != cutter.layer):
                raise ValueError("an early cut runs the split verify with L_e at the detector's layer, without "
                                 "teacher cutoffs, trace or D-cut (teacher='control' audits it)")
            finished_width = 1 if finished_width is None else finished_width
        if finished_width is not None and ((teacher != "cutoff" and dcut is None and cutter is None)
                                           or isinstance(finished_width, bool)
                                           or not isinstance(finished_width, int)
                                           or not 1 <= finished_width <= block_size):
            raise ValueError(f"a finished-row width must be an integer in [1, {block_size}], with teacher cutoffs "
                             "or D-cut")
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int) or budget < 1):
            raise ValueError(f"the token budget must be a positive integer, got {budget!r}")
        if verify == "split" and self.executor is None:
            raise ValueError("split verify needs an exit layer")
        if verify == "split" and not self.flash_attention:
            raise NotImplementedError("split verify uses the paged attention path")
        if collector is not None and verify != "full":
            raise ValueError("traces are collected from the full-width verify")
        if cutoffs is not None and verify != "split":
            raise ValueError("oracle cutoffs apply to the split verify")
        if self.scheduler != "static" and (collector is not None or cutoffs is not None or verify_width is not None):
            # A trace is per fixed row; the hardcut's per-row width comes from a budget over B rows.
            raise ValueError(f"scheduler {self.scheduler!r} covers the dflash, dcut and oracle teacher runs, "
                             "not traces or the hardcut")
        if not prompts or max_new_tokens < 1:
            raise ValueError("nonempty prompts and a positive output cap required")
        if block_size < 2 or self.draft is None:
            raise ValueError("the oracle engine runs DFlash only (block > 1 with a drafter)")
        split = verify == "split"
        force = accept == "force-oracle"
        runner = self.executor.runner if split else None
        # The [B, q] layers: the front of a split verify, the whole stack of a full one.
        rect = self.front if split else self.rect
        for held in (self.executor, self.front, self.rect):
            if held is not None:
                held.release()  # graphs of an earlier run hold its cache's addresses
        n = len(prompts)
        b = self._check_rows(prompts, rows)
        if min(len(p) for p in prompts) < 1:
            raise ValueError("empty prompt")
        capacity = max(len(p) for p in prompts) + max_new_tokens + block_size
        # The static suffix writes its padding K/V past the last row's tokens.
        cache = TargetCache(self.config, [len(p) for p in prompts[:b]],
                            capacity + (runner.room() if runner is not None else 0), flash_attention=self.flash_attention)
        dc = DraftCache(self.draft.config, [len(p) for p in prompts[:b]], capacity, flash_attention=self.flash_attention)
        tap = HiddenStateTap(self.target, self.draft.target_layer_ids, self.config.num_hidden_layers, self.draft_device)
        packed_taps = [split and layer >= self.executor.exit_layer for layer in tap.layer_ids]
        tokens, stamps, kept_log = [[] for _ in prompts], [[] for _ in prompts], [[] for _ in prompts]
        active = [False] * n
        hidden = None
        if collector is not None:
            collector.begin(prompts)
        if cutoffs is not None:
            cutoffs.begin(prompts)
        self.teacher_counters = {}
        if cutter is not None:
            cutter.reset()
        excluded = 0.0  # teacher seconds, kept out of decode_s and the timestamps
        captured = 0.0  # verify graph captures (front/full and suffix), the same
        draft_shapes = set()
        if self.first_draft not in self.FIRST_DRAFT:
            raise ValueError(f"first_draft must be one of {self.FIRST_DRAFT}")
        per_row = self.first_draft == "per-row"
        self.fill_draft_calls = 0
        feature_shape = None
        # Slots as in BatchEngine.run_batch: static and evict fill one slot per request.
        queue = list(range(n))
        slots = []
        sync()
        started = time.perf_counter()
        for slot in range(b):
            while True:
                row = queue.pop(0)
                prompt = prompts[row]
                pc = _bound_sliding_layers(DynamicCache(config=self.config))
                with self.phase("target_prefill", request=row):
                    with tap:
                        out = self.target(input_ids=prompt.to(self.device)[None], past_key_values=pc,
                                          use_cache=True, logits_to_keep=1)
                        selected = tap.states()
                    first = int(self.choose(out.logits[:, -1], natural_eos).item())
                now = time.perf_counter() - started
                tokens[row].append(first)
                stamps[row].append(now)
                active[row] = max_new_tokens > 1 and not (natural_eos and first in self.eos_ids)
                cache.lengths[slot] = len(prompt)
                with self.phase("cache_import", request=row):
                    cache.import_row(pc, slot)
                if per_row:
                    # BatchEngine.first_draft 'per-row': the row's first draft call alone, no padded batch.
                    feature = torch.cat(selected, dim=-1)
                    feature_shape = (feature.shape[-1], feature.dtype)
                    if active[row]:
                        with self.phase("first_draft_row", request=row):
                            self._row_first_draft(dc, slot, feature, first, block_size, capacity, b)
                else:
                    with self.phase("hidden_capture_projection", request=row):
                        feature = torch.cat(selected, dim=-1)
                        # Filled row by row into the padded batch, as BatchEngine.run_batch: never two copies.
                        if hidden is None:
                            hidden = feature.new_zeros((b, max(len(p) for p in prompts), feature.shape[-1]))
                        hidden[slot, :feature.shape[1]].copy_(feature[0])
                if self.observer:
                    self.observer.memory(cache, dc, selected, feature, None, phase="prefill_resident")
                del pc, out, selected, feature
                if active[row] or self.scheduler != "admit" or not queue:
                    break
            slots.append(row)
        sync()
        prefill_done = time.perf_counter() - started
        lengths = [len(prompts[r]) for r in slots]
        feature_lengths = lengths.copy()
        draft_starts = [0] * b
        if per_row and feature_shape is not None:
            # Every prompt is in the drafter's history (BatchEngine.run_batch): one zero-length context column.
            hidden = torch.zeros((b, 1, feature_shape[0]), dtype=feature_shape[1], device=self.draft_device)
            feature_lengths = [0] * b
            draft_starts = lengths.copy()
        request_lengths, request_draft = [len(p) for p in prompts], [0] * n
        compactions, admissions = [], []
        admit_prefill = 0.0
        clock = lambda: time.perf_counter() - started - excluded - captured  # noqa: E731
        steps = []
        step = 0
        first_commit = None
        while True:
            if queue and step > 0:
                for i in range(len(slots)):
                    while not active[slots[i]] and queue:
                        row = queue.pop(0)
                        first, active[row], stamp, prefill_s, context_s = self._admit(
                            row, prompts[row], i, cache, dc, tap, natural_eos=natural_eos,
                            max_new_tokens=max_new_tokens, block_size=block_size, capacity=capacity, clock=clock)
                        tokens[row].append(first)
                        stamps[row].append(stamp)
                        admit_prefill += prefill_s
                        admissions.append(dict(before_step=step, slot=i, request=row, replaced=slots[i],
                            prompt_tokens=len(prompts[row]), finished_at_prefill=not active[row],
                            prefill_s=prefill_s, context_s=context_s, first_token_s=stamp))
                        slots[i] = row
                        lengths[i] = draft_starts[i] = request_lengths[row] = request_draft[row] = len(prompts[row])
                        feature_lengths[i] = 0
            if not any(active[r] for r in slots):
                break
            if max_steps is not None and step >= max_steps:
                break
            floor = self._graph_floor(rect, verify_width or block_size, len(slots))
            keep = (self._evict_rows(slots, active, floor)
                    if self.scheduler != "static" and not queue and step > 0 else None)
            if keep is not None:
                sync()
                moved = time.perf_counter()
                rows_before = len(slots)
                with self.phase("evict_compact"):
                    cache.compact(keep)
                    dc.compact(keep)
                    hidden = hidden.index_select(0, torch.tensor(keep, device=hidden.device))
                    lengths = [lengths[i] for i in keep]
                    feature_lengths = [feature_lengths[i] for i in keep]
                    draft_starts = [draft_starts[i] for i in keep]
                    # The [B, q] graphs and the suffix graphs re-capture at the new size; their pools
                    # go back to the driver here, outside any capture (BatchEngine.run_batch).
                    for held in (self.executor, self.front, self.rect):
                        if held is not None:
                            held.release()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                sync()
                kept_slots = set(keep)
                compactions.append(dict(after_step=step - 1, rows_before=rows_before, rows_after=len(keep),
                    live_after=sum(active[slots[i]] for i in keep), floor=floor,
                    evicted=[slots[i] for i in range(rows_before) if i not in kept_slots],
                    moved_rows=sum(dest != src for dest, src in enumerate(keep)),
                    compact_s=time.perf_counter() - moved))
                slots = [slots[i] for i in keep]
            if self.observer:
                self.observer.step = step
                self.observer.active_rows = active.copy()
            timer = StepTimer(self.devices) if phase_sync else None
            if timer:
                timer.start()
            width = block_size
            # The target's input width: the hardcut verifies a prefix of the drafted block.
            vwidth = verify_width or width
            rows_now = len(slots)
            # Per slot from here to the records (static: slot i is request i).
            live = [active[r] for r in slots]
            anchor = [tokens[r][-1] for r in slots]
            widths = None
            lookup_started = time.perf_counter()
            prefix = collector.fingerprints.current(tokens) if collector is not None else None
            if cutoffs is not None:
                with self.phase("oracle_lookup"):
                    _, widths = cutoffs.lookup(step, live, lengths, anchor, tokens)
            elif split:
                widths = [width] * rows_now
            oracle_lookup_s = time.perf_counter() - lookup_started
            if timer:
                timer.mark("oracle_lookup")
            block = torch.full((rows_now, width), self.draft.mask_token_id, device=self.draft_device, dtype=torch.long)
            block[:, 0] = torch.tensor(anchor, device=self.draft_device)
            positions = torch.tensor(lengths, device=self.draft_device)[:, None] + torch.arange(width, device=self.draft_device)
            draft_ids = None
            with self.phase("first_draft" if step == 0 else "draft"):
                # Native DSpark (sample_from_anchor) reads the anchor and width - 2 masks: BatchEngine._draft_width.
                qw = self._draft_width(width)
                dc.prepare_context(draft_starts, feature_lengths, hidden.shape[1], qw)
                ctxpos = torch.tensor(draft_starts, device=self.draft_device)[:, None] + torch.arange(hidden.shape[1], device=self.draft_device)
                noise = self._noise(block[:, :qw])
                draft_shapes.add(tuple(noise.shape[:2]))
                dh = self.draft(target_hidden=hidden, noise_embedding=noise,
                    position_ids=torch.cat((ctxpos, positions[:, :qw]), -1), past_key_values=dc, use_cache=True)
                propose = getattr(self.draft, "propose_block", None)
                if propose is not None:
                    # DSpark / DFlash2 (as BatchEngine.run_batch): the drafter's own head and sequential greedy
                    # selection; EOS is never banned from the drafts (--output-policy natural only). An early cut
                    # also takes the drafter's own distribution of every draft (its logits in the draft vocabulary
                    # and the drafted index there) for the probe's drafter features.
                    if not natural_eos:
                        raise ValueError("DSpark / DFlash2 drafting supports --output-policy natural only")
                    if dcut is not None:
                        raise ValueError("D-cut reads the DFlash drafter's logits over the target vocabulary")
                    head = _output_head(self.target)
                    if cutter is not None:
                        drafted, logits, draft_ids = propose(dh[:, qw - (width - 1):], block[:, 0], head,
                                                             return_scores=True)
                    else:
                        drafted, logits = propose(dh[:, qw - (width - 1):], block[:, 0], head), None
                else:
                    logits = self.draft.compute_logits(dh[:, 1:].to(_output_head(self.target).weight.device), _output_head(self.target))
                    drafted = self.choose(logits, natural_eos)
                block[:, 1:] = drafted.to(self.draft_device)
                del dh, noise
                hidden = None
            selection = None
            if dcut is not None:
                # The PR's selection on the live rows: its host copy is the step's first wait on the drafter.
                with self.phase("dcut_select"):
                    selection = dcut.step(logits, drafted, [i for i in range(rows_now) if live[i]])
                keep_lens = iter(selection["keep"])
                widths = [next(keep_lens) + 1 if a else finished_width for a in live]
            if cutter is not None:
                with self.phase("early_cut_draft_features"):
                    cutter.drafted(logits, block, draft_ids=draft_ids)
            del logits, drafted, draft_ids
            draft_starts = lengths.copy()
            if timer:
                timer.mark("draft")
            cache.prepare(lengths, vwidth)
            taught = None
            if teacher:
                if timer:
                    timer.mark("prepare")
                taught = self._teacher(block, positions, cache, natural_eos, audit)
                excluded += taught.seconds
                if teacher == "cutoff":
                    widths = [m + 1 if a else finished_width or width for m, a in zip(taught.matches, live)]
                if timer:
                    timer.mark("oracle_teacher")
            layout = decide = None
            if split and cutter is None:
                layout = self.executor.layout(widths, width, cache)
            elif split:
                rows_live = live
                decide = lambda hidden: cutter.decide(  # noqa: E731
                    hidden, rows_live, finished_width, lambda w: self.executor.layout(w, width, cache))
            validation_s = 0.0
            block_cpu = None
            if cutoffs is not None and cutoffs.strict:
                # Audit: never run a forward on a stale cutoff.
                checked = time.perf_counter()
                block_cpu = block.tolist()
                cutoffs.check_block(step, block_cpu)
                validation_s += time.perf_counter() - checked
            if timer:
                timer.mark("prepare")
            if self.gdn_rollback == "prefix":
                transaction = (SplitGDNTransaction(cache) if split else
                               batch_gdn.GDNPrefixTransaction(cache, mode="prefix", deferred=True))
            else:
                transaction = None
            if split:
                scope = self.executor.split(layout, cache, transaction, timer, outputs=tap.layer_ids, decide=decide)
            elif timer and self.executor is not None:
                scope = self.executor.boundaries(timer)
            else:
                scope = nullcontext()
            graphs = rect.verify(cache, transaction, vwidth, tap.layer_ids) if rect is not None else nullcontext()
            verify_block = block[:, :vwidth] if vwidth < width else block
            verify_positions = positions[:, :vwidth] if vwidth < width else positions
            graph_before = dict(runner.stats) if runner is not None else None
            rect_before = dict(rect.stats) if rect is not None else None
            with self.phase("target_verify"):
                with scope as split_state, transaction if transaction is not None else nullcontext(), tap, graphs:
                    out = self.target(input_ids=verify_block.to(self.device), position_ids=verify_positions.to(self.device),
                        attention_mask=cache.masks(self.device, self.config.layer_types,
                            getattr(self.config, "sliding_window", None)),
                        past_key_values=cache, use_cache=True)
                    selected = tap.states()
                    if decide is not None:
                        layout, widths = split_state.layout, split_state.layout.widths
            graph_step = rect_step = None
            if runner is not None:
                graph_step = {k: runner.stats[k] - graph_before[k] for k in graph_before}
                captured += graph_step["capture_s"]  # one-time capture, kept out like the teacher
            if rect is not None:
                rect_step = {k: rect.stats[k] - rect_before[k] for k in rect_before}
                captured += rect_step["capture_s"]
            if timer:
                timer.mark("final_head" if self.executor is not None else "target_verify")
            with self.phase("sampling"):
                if split:
                    posterior = self.choose(out.logits[0], natural_eos).to(self.draft_device)
                    if block_cpu is None:
                        block_cpu = block.tolist()
                    flat = posterior.tolist()
                    post_cpu = [flat[a:z] for a, z in zip(layout.offsets, layout.offsets[1:])]
                    matches = []
                    for i, row_post in enumerate(post_cpu):
                        m = 0
                        while m < len(row_post) - 1 and block_cpu[i][m + 1] == row_post[m]:
                            m += 1
                        matches.append(m)
                else:
                    posterior = self.choose(out.logits, natural_eos).to(self.draft_device)
                    matches = (verify_block[:, 1:] == posterior[:, :-1]).int().cumprod(-1).sum(-1).tolist()
                    block_cpu, post_cpu = block.tolist(), posterior.tolist()
                if cutoffs is not None:
                    checked = time.perf_counter()
                    if not cutoffs.strict:
                        # Performance replay: checked at the step's existing host sync.
                        cutoffs.check_block(step, block_cpu)
                    for i in range(rows_now):
                        if live[i]:
                            w = widths[i]
                            cutoffs.check_acceptance(step, i, matches[i], w, post_cpu[i][w - 1],
                                                     block_cpu[i][w] if w < width else None)
                    validation_s += time.perf_counter() - checked
                agreement = None
                if taught is not None:
                    # equal: the candidate's own check gives the teacher's label; shorter: it rejects a
                    # retained draft; past: its last retained logits accept the first unretained draft.
                    agreement = []
                    for i in range(rows_now):
                        w = widths[i]
                        if not live[i]:
                            agreement.append(None)
                        elif matches[i] < taught.matches[i] and matches[i] < w - 1:
                            agreement.append("shorter")
                        elif w < width and matches[i] == w - 1 and post_cpu[i][w - 1] == block_cpu[i][w]:
                            agreement.append("past")
                        else:
                            agreement.append("equal" if matches[i] == taught.matches[i] else "longer")
            if timer:
                timer.mark("sampling")
            kept, accepted, committed, proposed, bonuses, active_before = [], [], [], [], [], active.copy()
            committed_tokens, forced = [], []
            commit_time = time.perf_counter() - started - excluded - captured
            for i, row in enumerate(slots):
                if not active[row]:
                    kept.append(0); accepted.append(0); committed.append(0); proposed.append(0)
                    bonuses.append(0); committed_tokens.append([]); forced.append(0)
                    continue
                count = 0
                accepted_here = 0
                # verify: the candidate's own greedy check; force-oracle: the teacher's A_i drafts,
                # the correction/bonus still from the candidate's logits at the last retained input.
                take = taught.matches[i] if force else matches[i]
                forced.append(max(take - matches[i], 0))
                candidates = block_cpu[i][1:take + 1] + [post_cpu[i][take]]
                for j, token in enumerate(candidates):
                    if len(tokens[row]) == max_new_tokens:
                        break
                    tokens[row].append(token); stamps[row].append(commit_time)
                    count += 1
                    accepted_here += int(j < take)
                    if natural_eos and token in self.eos_ids:
                        break
                kept.append(count)
                kept_log[row].append(count)
                accepted.append(accepted_here); committed.append(count); proposed.append(width - 1)
                bonuses.append(count - accepted_here)
                committed_tokens.append(tokens[row][len(tokens[row]) - count:])
                active[row] = len(tokens[row]) < max_new_tokens and not (natural_eos and tokens[row][-1] in self.eos_ids)
            if first_commit is None:
                first_commit = commit_time
            if collector is not None:
                collector.record(step=step, active=live, lengths=lengths, anchor=anchor, block=block_cpu,
                                 matches=matches, committed=committed, committed_tokens=committed_tokens, prefix=prefix)
            if cutoffs is not None and cutoffs.strict:
                cutoffs.check_commit(step, committed_tokens)
            if self.observer:
                self.observer.committed(step, kept, vwidth, live)
                self.observer.memory(cache, dc, selected, None, transaction, phase="verify_before_rollback")
            with self.phase("rollback_replay"):
                if transaction is not None:
                    transaction.commit(kept)
            if timer:
                timer.mark("commit")
            with self.phase("cache_update"):
                if split:
                    hidden = torch.cat([layout.expand(s) if packed else s for s, packed in zip(selected, packed_taps)], -1)
                else:
                    hidden = torch.cat(selected, -1)
                feature_lengths = kept.copy()
                lengths = [length + k for length, k in zip(lengths, kept)]
                cache.lengths = lengths.copy()
            if timer:
                timer.mark("feature_repack")
            if self.observer:
                self.observer.memory(cache, dc, selected, hidden, transaction)
            for i, row in enumerate(slots):
                request_lengths[row], request_draft[row] = lengths[i], draft_starts[i]
            # The records are per request (static: the slot lists as they are).
            per = lambda values, fill=0: per_request(slots, values, n, fill)  # noqa: E731
            record = dict(step=step, active_rows=active_before, proposed=per(proposed), accepted=per(accepted),
                committed=per(committed), correction_or_bonus=per(bonuses), kept=per(kept),
                active_after=active.copy(), output_lengths=list(map(len, tokens)),
                target_logical_lengths=request_lengths.copy(), draft_logical_lengths=request_draft.copy(),
                nominal_verify_width=vwidth, actual_verify_tokens=rows_now * vwidth,
                active_verify_tokens=sum(live) * vwidth,
                padding_tokens=(rows_now - sum(live)) * vwidth,
                rejected_or_uncommitted_input_tokens=sum(vwidth - k for k, a in zip(kept, live) if a),
                ghost_committed_tokens=0,
                raw_acceptance=per([m if a else None for m, a in zip(matches, live)], None),
                oracle_lookup_s=oracle_lookup_s, oracle_validation_s=validation_s, commit_s=commit_time)
            if teacher or runner is not None or rect is not None:  # the runs that report wall_*
                record["wall_commit_s"] = commit_time + excluded + captured
            if selection is not None:
                keep_lens = iter(selection["keep"])
                keep_lens = [next(keep_lens) if a else None for a in live]
                record.update(
                    dcut_num_draft_tokens=width - 1, dcut_bs=selection["bs"], dcut_profile_bs=selection["profile_bs"],
                    dcut_fallback=selection["fallback"], dcut_fallback_ratio=selection["ratio"],
                    dcut_candidates=selection["candidates"], dcut_candidate_costs_ms=selection["candidate_costs_ms"],
                    dcut_candidate_scores=selection["candidate_scores"], dcut_chosen=selection["chosen"],
                    dcut_keep_lens=per(keep_lens, None), dcut_keep_total=selection["keep_total"],
                    dcut_predicted_accepted=selection["predicted_accepted"],
                    # Live rows that kept fewer than n drafts and accepted all of them: the cut may have cost tokens.
                    dcut_cut_limited_rows=sum(k is not None and k < width - 1 and matches[i] == k
                                              for i, k in enumerate(keep_lens)),
                    dcut_select_s=selection["select_s"], dcut_select_gpu_ms=selection["select_gpu_ms"])
            if cutter is not None:
                cut = cutter.last
                record.update(early_cut=cutter.kind, early_cut_layer=cutter.layer,
                              early_cut_detector_s=cut["detector_s"], early_cut_readback_s=cut["readback_s"],
                              early_cut_layout_s=cut["layout_s"],
                              # Live rows whose kept prefix was accepted whole: the cut may have cost tokens.
                              early_cut_limited_rows=sum(a and w < width and matches[i] == w - 1
                                                         for i, (w, a) in enumerate(zip(widths, live))))
            if verify_width is not None:
                record.update(draft_width=width, verify_widths=[vwidth] * rows_now)
            if taught is not None:
                record.update(oracle_teacher_s=taught.seconds, oracle_teacher_forward_s=taught.forward_s,
                              oracle_restore_s=taught.restore_s, oracle_audit_s=taught.audit_s,
                              teacher_acceptance=per([m if a else None for m, a in zip(taught.matches, live)], None),
                              label_agreement=per(agreement, None))
                if force:
                    record["forced_extra_drafts"] = per([f if a else None for f, a in zip(forced, live)], None)
            if split:
                record.update(verify_widths=per(layout.widths, None),
                              retained_draft_tokens=per([w - 1 if a else 0 for w, a in zip(layout.widths, live)], None),
                              **self.executor.step_workload(layout, live))
            if graph_step is not None:
                record.update(suffix_graph=graph_step_kind(graph_step), suffix_graph_capture_s=graph_step["capture_s"])
            if rect_step is not None:
                record.update(verify_graph=graph_step_kind(rect_step), verify_graph_capture_s=rect_step["capture_s"])
            if budget is not None:
                if split:
                    counts = self.executor.counts()["moe"]
                    segments = [(rows_now * width, counts["front"]), (layout.physical, counts["suffix"])]
                else:
                    segments = [(rows_now * vwidth, self.moe_layers)]
                padding = sum(layers * (max(16, 1 << (t - 1).bit_length()) - t)
                              for t, layers in segments if layers and self.top_k and fastpath.moe_path(t, self.top_k) == "small")
                record.update(accept_policy=accept if teacher == "cutoff" else None,
                              moe_expected_calls=moe_calls(segments, self.top_k),
                              teacher_moe_expected_calls=(moe_calls([(rows_now * width, self.moe_layers)], self.top_k)
                                                          if teacher else None),
                              **budget_workload(budget=budget, num_layers=self.config.num_hidden_layers,
                                                exit_layer=self.executor.exit_layer if split else None, batch=rows_now,
                                                draft_width=width, widths=layout.widths if split else [vwidth] * rows_now,
                                                active=live,
                                                oracle=taught.matches if teacher == "cutoff" else None,
                                                candidate=matches, accepted=accepted, committed=committed,
                                                forced=forced if force else None, teacher=bool(teacher),
                                                moe_padding=padding))
            if self.scheduler != "static":
                record.update(physical_rows=rows_now, slot_requests=slots.copy())
            if timer:
                record["phase_s"] = timer.times
            steps.append(record)
            del out, selected, posterior, transaction
            step += 1
        sync()
        wall = time.perf_counter() - started
        for held in (self.executor, self.front, self.rect):
            if held is not None:
                held.release()
        end = wall - excluded - captured
        decode = end - prefill_done - admit_prefill
        total = sum(map(len, tokens))
        result = dict(tokens=tokens, kept=kept_log, steps=steps,
            e2e_s=end, decode_s=decode, prefill_s=prefill_done,
            ttft_s=[s[0] for s in stamps], first_speculative_commit_s=first_commit,
            request_latency_s=[s[-1] for s in stamps],
            tpot_s=[(s[-1] - s[0]) / (len(s) - 1) if len(s) > 1 else None for s in stamps],
            committed_output_tokens=total, decode_committed_output_tokens=total - n,
            output_tok_s=total / end, decode_tok_s=(total - n) / decode if decode > 0 else None,
            batch_decode_throughput_all_output_tok_s=total / decode if decode > 0 else None,
            input_lengths=[len(p) for p in prompts],
            output_timestamps_s=stamps, prefill_policy="sequential_unchunked",
            cache_policy="preallocated_scatter; draft_sliding_ring; GDN_" + {
                "prefix": "fused_recurrent_accepted_prefix", None: "none"}[self.gdn_rollback],
            gdn_rollback=self.gdn_rollback,
            static_finished_rows=FINISHED_ROW_POLICY if self.scheduler == "static" else "evicted",
            finished_row_width=(verify_width or (finished_width if teacher == "cutoff" or dcut is not None else None)
                                or block_size),
            attention_backend="flash_paged" if self.flash_attention and self.device.type == "cuda" else "masked_sdpa",
            verify_executor="split" if split else "full",
            actual_verify_tokens_meaning="input block tokens B*q: the front layers' width; "
                                         "suffix work is back_physical_tokens per step",
            draft_block_shapes=sorted(draft_shapes),
            truncated_at_steps=max_steps if max_steps is not None and any(active) else None)
        if self.scheduler != "static":
            result.update(self._scheduler_fields(b, n, compactions, admissions, admit_prefill))
        if dcut is not None:
            result.update(dcut=dict(policy=dcut.policy, num_draft_tokens=block_size - 1,
                                    select_s=sum(s["dcut_select_s"] for s in steps),
                                    select_gpu_ms=(sum(s["dcut_select_gpu_ms"] for s in steps)
                                                   if steps and steps[0]["dcut_select_gpu_ms"] is not None else None),
                                    fallback_steps=sum(s["dcut_fallback"] for s in steps),
                                    timing_policy=("selection inside decode_s (no added sync: its host copy of the "
                                                   "keep lengths is the step's first wait on the drafter); "
                                                   "dcut_select_s host time from the logits to the host record, "
                                                   "dcut_select_gpu_ms its kernels between CUDA events")))
        if cutter is not None:
            result.update(early_cut=dict(cutter.describe(), **{k: v for k, v in cutter.stats.items()},
                                         timing_policy=("decode_s keeps the drafter statistics (probe), the detector "
                                                        "at the boundary layer, its host read-back of the widths "
                                                        "(the mid-forward device sync) and the layout build")))
        if verify_width is not None:
            result.update(verify_width=verify_width, draft_width=block_size,
                          actual_verify_tokens_meaning="B * verify_width input positions on every target layer, "
                                                       "finished rows included")
        if teacher:
            labels = [a for s in steps for a in s["label_agreement"] if a is not None]
            result.update(teacher=teacher, wall_e2e_s=wall, wall_decode_s=wall - prefill_done,
                          oracle_teacher_excluded_s=excluded,
                          oracle_teacher_forward_s=sum(s["oracle_teacher_forward_s"] for s in steps),
                          oracle_restore_s=sum(s["oracle_restore_s"] for s in steps),
                          oracle_audit_s=sum(s["oracle_audit_s"] for s in steps), state_audit=audit,
                          teacher_fastpath_counters=dict(self.teacher_counters),
                          label_agreement_counts={k: labels.count(k) for k in ("equal", "shorter", "past", "longer")},
                          timing_policy="teacher verify (and the optional state audit) between device syncs, "
                                        "subtracted from e2e_s, decode_s and output timestamps; wall_* keep the wall clock")
        if rect is not None:
            result.update(verify_execution=dict(graph_execution(rect, steps), part="front" if split else "full"))
        if (runner is not None or rect is not None) and not teacher:
            result.update(wall_e2e_s=wall, wall_decode_s=wall - prefill_done)
        if runner is not None:
            kinds = [s.get("suffix_graph") for s in steps]
            result.update(suffix_execution=dict(
                path="static", graphs=runner.graphs, bucket=runner.bucket, minimum=runner.minimum(),
                steps={kind: kinds.count(kind) for kind in ("replay", "captured", "eager")},
                captures=sum(s["suffix_graph_capture_s"] > 0 for s in steps),
                capture_s=sum(s["suffix_graph_capture_s"] for s in steps),
                capture_failures=dict(runner.failures),
                padding_tokens=sum(s["suffix_padding_tokens"] for s in steps),
                timing_policy=("each graph capture (eager warmup + capture of every device segment at a new padded "
                               "count, between device syncs) is subtracted from e2e_s, decode_s and the output "
                               "timestamps, like the teacher; the step that captures replays its new graph")))
        if budget is not None:
            result.update(accept_policy=accept if teacher == "cutoff" else None, token_budget=budget,
                          workload_totals=aggregate_workload(steps))
        if collector is not None:
            result["trace"] = collector.finish(tokens, kept_log)
        if cutoffs is not None and max_steps is None:
            cutoffs.finish(tokens, step)
        result["first_draft"] = dict(mode=self.first_draft, fill_draft_calls=self.fill_draft_calls)
        return result
