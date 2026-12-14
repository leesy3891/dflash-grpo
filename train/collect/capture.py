"""Capture DFlash predictor states layer by layer, for the G1/G3-G7 figures.

Plain DFlash only: ``dflash.batch.BatchEngine`` at B = 1, static scheduler,
lossless GDN prefix rollback, eager verify (no CUDA graphs, so forward hooks
fire). The engine is used unmodified; this module reads it through the
observer interface and forward hooks and never feeds anything back. It does
not import or touch the continuous-batching sweep scripts.

Measurement schedule (per request): output token k (k = 0 is the prefill's
first token) is *measured* when ``skip <= k < skip + stride * max_measured``
and ``(k - skip) % stride == 0``; defaults 100 / 200 / 2 give k = 100, 102,
.., 498, at most 200 measured tokens. The predictor state of token k is the
state at the verify position that produced it: an accepted draft (class A),
the correction after the first rejected draft (R1), or the bonus after a fully
accepted block (B). Every verify block that holds a measured token is read in
full (all positions, all layers), so the first-reject neighbourhood (R+, G7)
comes from the same blocks.

    CUDA_VISIBLE_DEVICES=<uuid> python -m train.collect capture --model qwen3.5-9b
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .lens import Lens, block_metrics, calibrate

SCHEMA = "dflash.layer_repr/1"
# Position classes in a verify block, by the draft d_{j+1} the state at j predicts.
CLASS_CODES = dict(A=0, R1=1, Rplus=2, B=3, X=4)
CLASS_HELP = {
    "A": "j < tau: d_{j+1} accepted (committed)",
    "R1": "j == tau < W-1: d_{j+1} is the first rejected draft; the state commits the correction (committed)",
    "Rplus": "tau < j < W-1: after the first rejection, prefix holds a rejected draft (not committed)",
    "B": "j == tau == W-1: bonus after a fully accepted block, no draft to judge (committed)",
    "X": "j == W-1 > tau: last position of a rejected block, no draft (not committed)",
}
# Hashed into meta.json: the collector's files (train/collect) and the engine's (dflash/).
SOURCES = ("collect/__init__.py", "collect/capture.py", "collect/lens.py", "batch.py", "batch_gdn.py",
           "batch_attention.py", "model.py", "fastpath.py")


@dataclass(frozen=True)
class Schedule:
    skip: int = 100
    max_measured: int = 200
    stride: int = 2

    @property
    def end(self) -> int:
        return self.skip + self.stride * self.max_measured

    def measured(self, k: int) -> bool:
        return self.skip <= k < self.end and (k - self.skip) % self.stride == 0


def decoder_layers(target):
    from dflash.model import _decoder_layers
    config = getattr(target.config, "text_config", target.config)
    return _decoder_layers(target, config.num_hidden_layers)


def final_norm(target, layers):
    for module in target.modules():
        if module._modules.get("layers") is layers:
            norm = getattr(module, "norm", None)
            if norm is None:
                raise ValueError(f"{type(module).__name__} holds the decoder stack but no final norm")
            return norm
    raise ValueError("decoder stack's parent not found")


def make_lens(target, *, natural_eos: bool, eos_ids) -> Lens:
    from dflash.model import _output_head
    config = getattr(target.config, "text_config", target.config)
    head = _output_head(target)
    return Lens(final_norm(target, decoder_layers(target)), head.weight,
                softcap=getattr(config, "final_logit_softcapping", None),
                mask_ids=() if natural_eos else tuple(eos_ids))


def _hidden_arg(args, kwargs):
    return args[0] if args else kwargs["hidden_states"]


@torch.no_grad()
def calibration_states(target, prompt: torch.Tensor, positions: torch.Tensor) -> list[torch.Tensor]:
    """Every layer's residual stream at ``positions`` of one prompt, as the engine's own prefill computes it."""
    from transformers import DynamicCache
    from dflash.model import _bound_sliding_layers
    layers = decoder_layers(target)
    config = getattr(target.config, "text_config", target.config)
    out: list = [None] * (len(layers) + 1)

    def keep(index, state):
        out[index] = state[0, positions.to(state.device)].to("cpu", torch.bfloat16)

    handles = [layers[0].register_forward_pre_hook(
        lambda module, args, kwargs: keep(0, _hidden_arg(args, kwargs)), with_kwargs=True)]
    for i, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(
            lambda module, args, output, i=i: keep(i + 1, output[0] if isinstance(output, tuple) else output)))
    try:
        cache = _bound_sliding_layers(DynamicCache(config=config))
        device = target.get_input_embeddings().weight.device
        target(input_ids=prompt.to(device)[None], past_key_values=cache, use_cache=True, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    return out


class LayerProbe:
    """``BatchEngine`` observer plus forward hooks. Read-only."""

    def __init__(self, target, draft, lens: Lens, schedule: Schedule, *, natural_eos: bool, eos_ids,
                 save_states: bool = True, state_positions: str = "measured",
                 state_layers: int | list[int] | None = None):
        self.target, self.draft, self.lens, self.schedule = target, draft, lens, schedule
        self.layers = decoder_layers(target)
        self.num_layers = len(self.layers)
        self.natural_eos, self.eos_ids = natural_eos, set(eos_ids or ())
        self.save_states = save_states
        self.state_positions = state_positions  # 'measured' or 'all' (every read position with a draft)
        # raw states of layers 0..state_layers only (int), of the listed layers only (list), or of all (None)
        self.state_layers = state_layers
        self.current = None
        self.step = 0
        self.active_rows = None
        self.armed = False
        self.captured: dict[int, torch.Tensor] = {}
        self.draft_logits = None
        self.handles = []
        self.request = None

    # -- BatchEngine observer interface --------------------------------------
    @contextmanager
    def phase(self, name, **metadata):
        before, self.current = self.current, name
        try:
            yield
        finally:
            self.current = before

    def committed(self, *args, **kwargs):
        pass

    def memory(self, *args, **kwargs):
        pass

    # -- hooks ---------------------------------------------------------------
    def install(self):
        def first(module, args, kwargs):
            if self.armed:
                self.captured[0] = _hidden_arg(args, kwargs).detach().clone()

        def after(index):
            def hook(module, args, output):
                if self.armed:
                    state = output[0] if isinstance(output, tuple) else output
                    self.captured[index] = state.detach().clone()
            return hook

        self.handles.append(self.layers[0].register_forward_pre_hook(first, with_kwargs=True))
        for i, layer in enumerate(self.layers):
            self.handles.append(layer.register_forward_hook(after(i + 1)))
        self.handles.append(self.target.register_forward_pre_hook(self._before_target, with_kwargs=True))
        self.handles.append(self.target.register_forward_hook(self._after_target, with_kwargs=True))
        original = self.draft.compute_logits

        def compute_logits(hidden, head):
            logits = original(hidden, head)
            if self.request is not None and self.current in ("first_draft", "draft"):
                self.draft_logits = logits[0].detach()
            return logits

        self.draft.compute_logits = compute_logits  # instance attribute; remove() restores the method

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.draft.__dict__.pop("compute_logits", None)

    def begin(self, index: int, prompt_tokens: int, max_new_tokens: int):
        self.request = index
        self.prompt_tokens = prompt_tokens
        self.max_new_tokens = max_new_tokens
        self.blocks: list[dict] = []
        self.verifies: list[dict] = []
        self.states: list[torch.Tensor] = []
        self.state_index: list[tuple[int, int]] = []

    def end(self) -> dict:
        self.request = None
        self.armed = False
        self.captured.clear()
        return dict(blocks=self.blocks, verifies=self.verifies, states=self.states, state_index=self.state_index)

    def _before_target(self, module, args, kwargs):
        self.armed = False
        self.captured.clear()
        if self.request is None or self.current != "target_verify":
            return
        positions = kwargs["position_ids"]
        k_first = int(positions[0, 0]) + 1 - self.prompt_tokens
        self.armed = any(self.schedule.measured(k_first + j) for j in range(positions.shape[1]))

    def _after_target(self, module, args, kwargs, output):
        if self.request is None or self.current != "target_verify":
            return
        ids, positions = kwargs["input_ids"][0], kwargs["position_ids"][0]
        width = ids.shape[0]
        logits = output.logits[0]
        posterior = self.lens.mask(logits.float()).argmax(-1).to(ids.device)  # the engine's choose()
        tau = int((ids[1:] == posterior[:-1]).int().cumprod(0).sum())
        k_first = int(positions[0]) + 1 - self.prompt_tokens
        committed = []
        for token in ids[1:tau + 1].tolist() + [int(posterior[tau])]:
            if k_first + len(committed) >= self.max_new_tokens:
                break
            committed.append(token)
            if self.natural_eos and token in self.eos_ids:
                break
        self.verifies.append(dict(k_first=k_first, tau=tau, committed=committed, captured=self.armed))
        if self.armed:
            missing = [i for i in range(self.num_layers + 1) if i not in self.captured]
            if missing:
                raise RuntimeError(f"layers {missing[:5]} not captured: hooks did not fire (CUDA graphs?)")
            states = torch.stack([self.captured[i][0].to(self.lens.device, torch.float32)
                                  for i in range(self.num_layers + 1)])
            metrics = block_metrics(self.lens, states, logits, self.draft_logits, ids)
            j = np.arange(width)
            cls = np.full(width, CLASS_CODES["Rplus"], dtype=np.int8)
            cls[j < tau] = CLASS_CODES["A"]
            cls[j == tau] = CLASS_CODES["R1"] if tau < width - 1 else CLASS_CODES["B"]
            if tau < width - 1:
                cls[width - 1] = CLASS_CODES["X"]
            k = k_first + j
            is_committed = j < len(committed)
            measured = np.array([bool(c) and self.schedule.measured(int(kk)) for c, kk in zip(is_committed, k)])
            block_index = len(self.blocks)
            metrics.update(cls=cls, committed=is_committed, measured=measured, k=k.astype(np.int32),
                           verify=np.int32(len(self.verifies) - 1), tau=np.int32(tau), k_first=np.int32(k_first),
                           has_draft_logits=np.bool_(self.draft_logits is not None))
            self.blocks.append(metrics)
            if self.save_states:
                keep = measured if self.state_positions == "measured" else cls != CLASS_CODES["X"]
                listed = isinstance(self.state_layers, (list, tuple))
                for pos in np.flatnonzero(keep):
                    top = None if self.state_layers is None or listed else self.state_layers + 1
                    sel = states[list(self.state_layers), pos] if listed else states[:top, pos]
                    self.states.append(sel.to("cpu", torch.bfloat16))
                    self.state_index.append((block_index, int(pos)))
            self.captured.clear()
        self.armed = False
        self.draft_logits = None


def _stack_blocks(blocks: list[dict]) -> dict[str, np.ndarray]:
    if not blocks:
        return {}
    return {name: np.stack([b[name] for b in blocks]) for name in blocks[0]}


def _check_against_engine(record: dict, result: dict) -> dict:
    """The probe's own reading of every verify against what the engine committed."""
    tokens = result["tokens"][0]
    rebuilt = [tokens[0]]
    for verify in record["verifies"]:
        if verify["k_first"] != len(rebuilt):
            return dict(ok=False, reason=f"verify at k={verify['k_first']}, engine had {len(rebuilt)} tokens")
        rebuilt.extend(verify["committed"])
    taus = [v["tau"] for v in record["verifies"]]
    engine_taus = [step["raw_acceptance"][0] for step in result["steps"]]
    ok = rebuilt == tokens and taus == engine_taus
    return dict(ok=ok, tokens_match=rebuilt == tokens, tau_match=taus == engine_taus,
                verifies=len(taus), engine_steps=len(engine_taus))


def source_hashes() -> dict:
    import dflash
    roots = dict(collect=Path(__file__).resolve().parents[1], engine=Path(dflash.__file__).resolve().parent)
    out = {}
    for name in SOURCES:
        path = roots["collect" if name.startswith("collect/") else "engine"] / name
        if path.exists():
            out[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


@torch.no_grad()
def run(target, draft, prompts: list[torch.Tensor], *, eos_ids, out_dir, schedule: Schedule = Schedule(),
        natural_eos: bool = True, block_size: int = 16, calib_positions: int = 2048, calib_min_position: int = 64,
        affine: bool = True, alphas=(1e-3, 1e-2, 1e-1, 1.0), seed: int = 42, save_states: bool = True,
        state_positions: str = "measured", state_layers: int | list[int] | None = None,
        calib_requests: int | None = None,
        resume: bool = False, request_ids=None, meta_extra=None, log=print) -> dict:
    """Calibrate on the prompts' prefill, then decode each prompt alone and capture."""
    from dflash.batch import BatchEngine
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    config = getattr(target.config, "text_config", target.config)
    lens = make_lens(target, natural_eos=natural_eos, eos_ids=eos_ids)
    num_layers = config.num_hidden_layers

    started = time.perf_counter()
    generator = torch.Generator().manual_seed(seed)
    samples: list[list[torch.Tensor]] = [[] for _ in range(num_layers + 1)]
    for index, prompt in enumerate(prompts[:calib_requests]):
        lo = min(calib_min_position, max(len(prompt) - 1, 0))
        span = len(prompt) - lo
        take = min(calib_positions, span)
        positions = (lo + torch.randperm(span, generator=generator)[:take]).sort().values
        for layer, state in enumerate(calibration_states(target, prompt, positions)):
            samples[layer].append(state)
        log(f"calibration prefill {index + 1}/{len(prompts[:calib_requests])}: {take} of {len(prompt)} positions")
    samples = [torch.cat(s) for s in samples]
    calibration = calibrate(lens, samples, affine=affine, alphas=alphas, seed=seed, log=log)
    del samples
    torch.save(dict(mu=lens.mu.cpu(), median=lens.median.cpu()), out_dir / "calibration.pt")
    calibration["seconds"] = time.perf_counter() - started

    probe = LayerProbe(target, draft, lens, schedule, natural_eos=natural_eos, eos_ids=eos_ids,
                       save_states=save_states, state_positions=state_positions, state_layers=state_layers)
    engine = BatchEngine(target, draft, eos_ids=eos_ids, gdn_rollback="prefix", verify_graphs=False,
                         scheduler="static", observer=probe)
    requests = []
    probe.install()
    try:
        for index, prompt in enumerate(prompts):
            summary = out_dir / f"request_r{index}.json"
            if resume and summary.exists():
                requests.append(json.loads(summary.read_text()))
                log(f"request {index + 1}/{len(prompts)}: done earlier, skipped")
                continue
            t0 = time.perf_counter()
            probe.begin(index, len(prompt), schedule.end)
            result = engine.run_batch([prompt], schedule.end, block_size=block_size, natural_eos=natural_eos)
            record = probe.end()
            check = _check_against_engine(record, result)
            if not check["ok"]:
                raise RuntimeError(f"request {index}: probe disagrees with the engine: {check}")
            blocks = _stack_blocks(record["blocks"])
            if blocks:
                np.savez_compressed(out_dir / f"blocks_r{index}.npz", **blocks)
            if save_states and record["states"]:
                saved = dict(states=torch.stack(record["states"]),
                             block=torch.tensor([b for b, _ in record["state_index"]]),
                             pos=torch.tensor([p for _, p in record["state_index"]]))
                if isinstance(state_layers, (list, tuple)):  # the layout train/extract_traces.py reads
                    saved["layers"] = torch.tensor(list(state_layers))
                torch.save(saved, out_dir / f"states_r{index}.pt")
            (out_dir / f"verifies_r{index}.json").write_text(json.dumps(record["verifies"]))
            measured = blocks["measured"] if blocks else np.zeros((0, block_size), bool)
            cls = blocks["cls"] if blocks else np.zeros((0, block_size), np.int8)
            counts = {name: int(((cls == code) & measured).sum()) for name, code in CLASS_CODES.items()}
            taus = [v["tau"] for v in record["verifies"]]
            window = [v["tau"] for v in record["verifies"] if v["captured"]]
            lens_check = float(blocks["lens_check_top1"].mean()) if blocks else None
            requests.append(dict(
                index=index, id=(request_ids or [None] * len(prompts))[index], prompt_tokens=len(prompt),
                output_tokens=len(result["tokens"][0]), verifies=len(taus), captured_blocks=len(record["blocks"]),
                measured=int(measured.sum()), measured_by_class=counts,
                tau_mean_all=float(np.mean(taus)) if taus else None,
                tau_mean_captured=float(np.mean(window)) if window else None,
                lens_final_top1_agreement=lens_check, engine_check=check,
                seconds=time.perf_counter() - t0))
            summary.write_text(json.dumps(requests[-1]))
            log(f"request {index + 1}/{len(prompts)}: {len(result['tokens'][0])} tokens, "
                f"{len(record['blocks'])} blocks read, measured {counts}, tau {requests[-1]['tau_mean_captured']}, "
                f"lens(L)=final top-1 {lens_check}")
    finally:
        probe.remove()
    meta = dict(
        schema=SCHEMA, created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        command=sys.argv, schedule=dict(asdict(schedule), end=schedule.end, max_new_tokens=schedule.end),
        natural_eos=natural_eos, block_size=block_size, seed=seed,
        engine=dict(engine="dflash.batch.BatchEngine", batch=1, scheduler="static", gdn_rollback="prefix",
                    verify_graphs=False),
        num_layers=num_layers, hidden_size=int(config.hidden_size), vocab_size=lens.vocab,
        state_layers=(list(state_layers) if isinstance(state_layers, (list, tuple)) else
                      num_layers if state_layers is None else min(state_layers, num_layers)),
        layer_types=list(getattr(config, "layer_types", None) or ["full_attention"] * num_layers),
        draft_target_layer_ids=list(getattr(draft, "target_layer_ids", []) or []),
        final_logit_softcapping=lens.softcap, eos_ids=sorted(set(eos_ids or ())),
        classes=CLASS_CODES, class_help=CLASS_HELP,
        layer_index="0 = embedding output (decoder layer 0 input); l = output of decoder layer l-1",
        calibration=calibration, requests=requests, source_sha256=source_hashes(), **(meta_extra or {}))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    log(f"wrote {out_dir}")
    return meta


def parser():
    from dflash.batch_sweep import MODELS
    p = argparse.ArgumentParser(prog="python -m train.collect capture",
                                description="Layer-wise predictor states of plain DFlash (B = 1).")
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--record-dir", help="default: record_layer_repr/<model>_8k_<YYYYMMDD> (the run is <dir>/<model>)")
    p.add_argument("--prompt-manifest", default="inputs/lbp_8k_32docs.json",
                   help="pinned LongBench Pro documents (ids + token hashes); the first --requests are used")
    p.add_argument("--context-length", type=int, default=8192)
    p.add_argument("--requests", type=int, default=6)
    p.add_argument("--skip-tokens", type=int, default=100, help="output tokens before the first measured one")
    p.add_argument("--max-measured", type=int, default=200, help="measured tokens per request at most")
    p.add_argument("--stride", type=int, default=2, help="one measured token every N output tokens")
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--eos", choices=("natural", "ignore"), default="natural")
    p.add_argument("--num-gpus", type=int, default=1, help="target layer blocks on visible devices 0 .. N-1")
    p.add_argument("--draft-device", type=int, default=0)
    p.add_argument("--calib-positions", type=int, default=2048, help="prompt positions per request for calibration")
    p.add_argument("--calib-min-position", type=int, default=64, help="skip the attention-sink prefix")
    p.add_argument("--no-affine", action="store_true", help="logit lens only")
    p.add_argument("--affine-alphas", default="1e-3,1e-2,1e-1,1")
    p.add_argument("--no-states", action="store_true", help="skip the raw states (G4 probes need them)")
    p.add_argument("--state-positions", choices=("measured", "all"), default="measured",
                   help="raw states of the measured tokens only (A / R1 / B), or of every read position with a "
                        "draft (adds unmeasured A and every R+; for G8)")
    p.add_argument("--state-layers", type=int, help="raw states of layers 0..N only (default: all)")
    p.add_argument("--state-layer-list", help="raw states of these layers only, e.g. 3,12 (overrides --state-layers; "
                                              "the states file lists them under 'layers')")
    p.add_argument("--prompt-rows", help="prompts already frozen by `python -m train.collect sets` (a JSON with "
                                         "'rows'); skips the LongBench Pro manifest. --requests 0 = every row")
    p.add_argument("--calib-requests", type=int, help="calibrate on the first N prompts only (default: all)")
    p.add_argument("--resume", action="store_true", help="skip requests whose request_r<i>.json exists")
    p.add_argument("--reasoning", choices=("on", "off"), default="on")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--moe-max-dense-pairs", type=int, default=256)
    p.add_argument("--moe-large-kernel", choices=("fused", "grouped_mm"), default="fused")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    from transformers import AutoTokenizer
    from dflash import fastpath
    from dflash.arch import env, loader, models
    from dflash.batch_sweep import prepare_prompts
    from dflash.benchmark import stop_token_ids

    date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d")
    record_dir = Path(args.record_dir or f"record_layer_repr/{args.model}_8k_{date}")
    run_dir = record_dir / args.model
    if args.prompt_rows:
        rows = json.loads(Path(args.prompt_rows).read_text())["rows"]
        rows = rows[:args.requests] if args.requests else rows
    else:
        prepare_prompts(SimpleNamespace(models=[args.model], batch_sizes=[args.requests], documents=None,
                                        context_lengths=[args.context_length], record_dir=str(record_dir),
                                        resume=True, prompt_ids_from=args.prompt_manifest, seed=args.seed,
                                        reasoning=args.reasoning))
        rows = json.loads((run_dir / f"prompts_s{args.context_length}.json").read_text())["rows"][:args.requests]
    if torch.cuda.device_count() < max(args.num_gpus, args.draft_device + 1):
        raise RuntimeError(f"need {max(args.num_gpus, args.draft_device + 1)} visible GPUs, "
                           f"found {torch.cuda.device_count()}")
    for device in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(device)
        print(f"cuda:{device} free {free / 2**30:.1f} / {total / 2**30:.1f} GiB", flush=True)
    fastpath.set_max_dense_pairs(args.moe_max_dense_pairs)
    fastpath.set_moe_large_kernel(args.moe_large_kernel)
    pair = models.resolve(args.model)
    target, target_report = loader.load_target(pair.target, devices=list(range(args.num_gpus)))
    draft, draft_report = loader.load_draft(pair.draft, device=args.draft_device)
    tokenizer = AutoTokenizer.from_pretrained(pair.target)
    eos_ids = stop_token_ids(target, tokenizer)
    prompts = [torch.tensor(row["input_ids"], dtype=torch.long) for row in rows]
    run(target, draft, prompts, eos_ids=eos_ids, out_dir=run_dir,
        schedule=Schedule(args.skip_tokens, args.max_measured, args.stride),
        natural_eos=args.eos == "natural", block_size=args.block_size, calib_positions=args.calib_positions,
        calib_min_position=args.calib_min_position, affine=not args.no_affine,
        alphas=tuple(float(a) for a in args.affine_alphas.split(",")), seed=args.seed,
        save_states=not args.no_states, state_positions=args.state_positions,
        state_layers=([int(x) for x in args.state_layer_list.split(",")] if args.state_layer_list
                      else args.state_layers),
        calib_requests=args.calib_requests, resume=args.resume, request_ids=[row["id"] for row in rows],
        meta_extra=dict(model=args.model, target=pair.target, draft=pair.draft, args=vars(args),
                        environment=env.manifest(), target_report=target_report, draft_report=draft_report,
                        prompt_rows=[dict(id=r["id"], task=r.get("task"), actual_tokens=r["actual_tokens"],
                                          token_sha256=r["token_sha256"]) for r in rows]),
        log=lambda line: print(line, flush=True))
