"""CUDA graphs for the rectangular verify forward: ``[B, w]`` on every layer.

The baseline DFlash verify (``BatchEngine``), the hardcut and the layer-cut
front (``OracleBatchEngine``) run decoder layers on a ``[B, w]`` block of one
shape for the whole run; so does the AR decode (``BatchEngine``, ``w = 1``). ``RectRunner`` captures those layers at the run's
first verify -- one graph per device segment -- and replays them; the
oracle modes' packed suffix has its own runner (``verify_split.SuffixRunner``)
so that every mode's verify layers run by graphs, or none do.

The kernels are the eager forward's, on the same inputs: the KV scatter, the
paged flash call, the GDN forward with batch_gdn's deferred recurrence, and
the expert dispatch. What the host decided per step goes to fixed device
storage before the replay: the KV write positions and each row's used length
(``FieldStore``). The flash call's key bound is the cache capacity instead of
the step's longest row; it bounds the grid only, each row reads its own
length.

A forward changes the cache in place twice: the KV scatter (the same values
again on a repeat) and the GDN conv windows, which ``update_conv_state``
advances by the block. The eager warmup before a capture runs the forward
once, so the windows are saved before it and restored after the capture; the
replay then advances them once, as the eager forward does.

The AR decode's GDN transaction is not deferred: the forward advances the
recurrent state in place, finished rows by 0 tokens. Under a graph the
per-row step counts are a third field (live 1, finished 0), always applied --
the eager forward skips them when every row is live, which runs the same
arithmetic -- and the warmup's state advance is undone like the windows'.

Qwen3 / Qwen3.5 stacks only (full attention on the paged flash kernel, GDN);
expert calls must take the fused path, which has no host sync. A run whose
block cannot be captured stays on the plain eager forward.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import partial
import time
import weakref

import torch

from . import batch_gdn, fastpath
from .batch_attention import PagedKV
from .cuda_graphs import FieldStore, Graph, capturing, segments, sync
from .model import _decoder_layers

FAMILIES = {"Qwen3DecoderLayer", "Qwen3_5DecoderLayer", "Qwen3_5MoeDecoderLayer"}
_MISSING = object()


def supported(target, config):
    """Whether ``RectRunner`` covers this target: Qwen3 / Qwen3.5 layers, full attention and GDN only."""
    layers = _decoder_layers(target, config.num_hidden_layers)
    types = set(getattr(config, "layer_types", None) or ["full_attention"])
    return {type(layer).__name__ for layer in layers} <= FAMILIES and types <= {"full_attention", "linear_attention"}


class _Recorder(batch_gdn.GDNPrefixTransaction):
    """The GDN entries of a warmup or capture, with their layer IDs: the commit of
    ``GDNPrefixTransaction`` ignores the ID, ``SplitGDNTransaction`` checks it."""

    def __init__(self, cache):
        super().__init__(cache, mode="prefix", deferred=True)
        self.cache = cache
        self.layer_of = {layer.recurrent_states[0].data_ptr(): index for index, layer in enumerate(cache.layers)
                         if hasattr(layer, "recurrent_states") and layer.recurrent_states[0] is not None}

    def recur(self, q, k, v, g, beta, state):
        fastpath._count("gdn:batch_recurrent")
        layer = self.layer_of[state.data_ptr()]
        out = batch_gdn.recurrence(q, k, v, g, beta, state)
        self.entries.append((layer, self.cache.layers[layer], [q, k, v, g, beta, self._conv], []))
        self._conv = None
        return out, state


class _ARRecorder(batch_gdn.GDNPrefixTransaction):
    """The AR transaction of a warmup or capture: the per-row step counts read from the runner's fixed field,
    so the replay freezes the rows finished at its own step."""

    def __init__(self, cache, runner):
        batch = len(cache.write_lengths)
        super().__init__(cache, mode="prefix", lengths=[1] * batch, deferred=False)
        self.frozen = True
        for device in runner.devices:
            self._on[str(device)] = runner.lengths(device)


def ar_transaction(transaction, width):
    """Whether ``transaction`` is the AR decode's: batch_gdn prefix mode, not deferred, per-row lengths."""
    return (width == 1 and isinstance(transaction, batch_gdn.GDNPrefixTransaction) and transaction.mode == "prefix"
            and not transaction.deferred and transaction.lengths is not None)


class RectCacheView:
    """``past_key_values`` of the captured layers: the ``TargetCache``, written and
    read through the runner's fixed fields. No ``to`` method, so accelerate's
    device hooks pass it through."""

    def __init__(self, cache, runner):
        self.cache = cache
        self.runner = runner

    @property
    def layers(self):
        return self.cache.layers

    def has_previous_state(self, *args, **kwargs):
        return self.cache.has_previous_state(*args, **kwargs)

    def update_conv_state(self, *args, **kwargs):
        return self.cache.update_conv_state(*args, **kwargs)

    def update_recurrent_state(self, *args, **kwargs):
        return self.cache.update_recurrent_state(*args, **kwargs)

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        """``TargetCache.update`` with the step's write positions from fixed storage."""
        if layer_idx not in self.cache.buffers:
            raise RuntimeError(f"layer {layer_idx} has no preallocated KV; the prefill import must run first")
        buffers = self.cache.buffers[layer_idx]
        b, h, q, d = key_states.shape
        positions, fixed = self.runner.fields(key_states.device)
        indices = positions.view(b, q)[:, None, :, None].expand(b, h, q, d)
        for dest, src in zip(buffers, (key_states, value_states)):
            dest.scatter_(2, indices, src)
        key = buffers[0][:]
        key._dflash_paged_kv = PagedKV(buffers, None, None, "target", fixed=fixed)
        return key, buffers[1]


class _State:
    """One verify forward under the runner."""

    def __init__(self, runner, cache, transaction, outputs):
        self.view = RectCacheView(cache, runner)
        self.transaction = transaction
        # The layers whose outputs the forward returns: taps in range and the last.
        self.wanted = tuple(sorted({i for i in outputs if i in runner.layer_set} | {runner.indices[-1]}))
        self.results = {}
        self.forwards = {}


def _stub(index, state, hidden, *args, **kwargs):
    """A captured layer: its result (the runner computed it) or its input."""
    return state.results.get(index, hidden)


class RectRunner:
    """Decoder layers ``indices`` of a ``[B, w]`` verify, by one CUDA graph per device segment.

    ``verify(cache, transaction, width, outputs)`` scopes one forward of the
    target: a pre-hook on the first layer runs them all (capture at the run's
    first forward, replay after), stubs hand the results to the model's loop.
    ``stats['capture_s']`` is the capture's time, for the engine to exclude
    like the teacher. ``release()`` drops the graphs (they hold the cache's
    addresses).
    """

    def __init__(self, target, config, indices, *, graphs=True):
        self.layers = _decoder_layers(target, config.num_hidden_layers)
        self.indices = list(indices)
        if not self.indices:
            raise ValueError("no layers to capture")
        if not supported(target, config):
            raise NotImplementedError("rectangular graphs cover Qwen3 / Qwen3.5 stacks of full-attention and "
                                      "GDN layers only")
        self.layer_set = set(self.indices)
        types = list(getattr(config, "layer_types", None) or ["full_attention"] * config.num_hidden_layers)
        self.gdn = [i for i in self.indices if types[i] == "linear_attention"]
        moe = any(hasattr(m, "gate_up_proj") and hasattr(m, "has_gate")
                  for i in self.indices for m in self.layers[i].modules())
        self.top_k = (getattr(config, "num_experts_per_tok", None) if moe else None)
        self.segments = segments(self.layers, self.indices)
        self.devices = list(dict.fromkeys(s.device for s in self.segments))
        self.graphs = graphs
        self.stores, self.inputs, self.constants, self._fields = {}, {}, {}, {}
        self.captured, self.pools, self.streams = {}, {}, {}
        self.shape = None
        self._cache = None
        self.stats = dict(captures=0, capture_s=0.0, replays=0, eager=0)
        self.failures = {}

    def describe(self):
        return dict(graphs=self.graphs, layers=[self.indices[0], self.indices[-1]],
                    segments=[dict(device=str(s.device), layers=[s.layers[0], s.layers[-1]]) for s in self.segments],
                    fields="KV write positions and used lengths per step in fixed device storage; flash key bound "
                           "= cache capacity")

    def capturable(self, batch, width, transaction=None):
        """CUDA, MoE calls on the fused path (the small one syncs the host), and GDN
        verifies through batch_gdn's deferred prefix transaction: the recorder's
        entries are that transaction's (no snapshots, no mixer replay). The AR
        decode (width 1) through the non-deferred one with per-row lengths."""
        if not self.graphs or any(d.type != "cuda" for d in self.devices):
            return False
        if self.gdn and not ((isinstance(transaction, batch_gdn.GDNPrefixTransaction)
                              and transaction.mode == "prefix" and transaction.deferred)
                             or ar_transaction(transaction, width)):
            return False
        return self.top_k is None or fastpath.moe_path(batch * width, self.top_k) == "fused"

    def release(self):
        """Drop the graphs and their pools."""
        self.captured.clear()
        self.pools.clear()
        self._cache = None

    def _prepare(self, cache, width, lengths=None):
        """The step's fields; ``lengths`` (AR on GDN stacks) adds each row's GDN step count."""
        batch = len(cache.write_lengths)
        shape = (batch, width, cache.capacity, lengths is not None)
        if self.shape != shape:
            self.release()
            self.stores.clear()
            self.inputs.clear()
            self.constants.clear()
            self.shape = shape
            for device in self.devices:
                count = torch.arange(batch + 1, device=device, dtype=torch.int32)
                self.constants[str(device)] = (count * width, count * cache.capacity,
                                               torch.arange(batch, device=device, dtype=torch.int32)[:, None])
                self.stores[str(device)] = FieldStore(device, (batch * width, batch * (1 + (lengths is not None))))
        if self._cache is None or self._cache() is not cache:
            self.release()
            self._cache = weakref.ref(cache)
        write = cache.write_lengths
        host = (torch.tensor([n + j for n in write for j in range(width)], dtype=torch.long),
                torch.tensor([n + width for n in write] + list(lengths or ()), dtype=torch.int32))
        for device in self.devices:
            positions, small = self.stores[str(device)].load(host)
            self._fields[str(device)] = (positions, small[:batch], small[batch:] if lengths is not None else None)

    def fields(self, device):
        """(write positions [B * w], (cu_q, cu_k, used, pages)) of this step on ``device``."""
        key = str(device)
        positions, used, _ = self._fields[key]
        cu_q, cu_k, pages = self.constants[key]
        return positions, (cu_q, cu_k, used, pages)

    def lengths(self, device):
        """The AR step's GDN step count per row on ``device`` (fixed storage)."""
        return self._fields[str(device)][2]

    @contextmanager
    def verify(self, cache, transaction, width, outputs=()):
        """The next target forward's layers by graph; a block that cannot be captured stays eager."""
        if not self.capturable(len(cache.write_lengths), width, transaction):
            self.stats["eager"] += 1
            yield None
            return
        self._prepare(cache, width, transaction.lengths if ar_transaction(transaction, width) else None)
        state = _State(self, cache, transaction, outputs)
        handles, patched = [], []
        try:
            handles.append(self.layers[self.indices[0]].register_forward_pre_hook(
                partial(self._pre_hook, state), with_kwargs=True))
            for index in self.indices:
                layer = self.layers[index]
                patched.append((layer, layer.__dict__.get("forward", _MISSING)))
                state.forwards[index] = layer.forward
                layer.forward = partial(_stub, index, state)
            yield state
        finally:
            for handle in handles:
                handle.remove()
            for module, previous in reversed(patched):
                if previous is _MISSING:
                    del module.forward
                else:
                    module.forward = previous
            state.results = {}

    def _pre_hook(self, state, module, args, kwargs):
        hidden = args[0] if args else kwargs.pop("hidden_states")
        if len(args) > 1 and args[1] is not None:
            raise NotImplementedError("per-layer decoder inputs are not captured")
        layer_kwargs = dict(kwargs, attention_mask=None, position_ids=None, past_key_values=state.view)
        state.results = self.run(state, hidden, layer_kwargs)
        return (hidden, *args[1:]), kwargs

    def _input(self, device, name, like):
        key = (str(device), name)
        if key not in self.inputs:
            if capturing():
                raise RuntimeError(f"input {name} allocated during a capture")
            self.inputs[key] = like.new_zeros(like.shape, device=device)
        return self.inputs[key]

    def run(self, state, hidden, kwargs):
        """The layers of one forward from the first one's input ``hidden`` [B, w, H]."""
        cos, sin = kwargs.pop("position_embeddings")
        self._input(self.devices[0], "hidden", hidden).copy_(hidden)
        for device in self.devices:
            self._input(device, "hidden", hidden)
            self._input(device, "cos", cos).copy_(cos)
            self._input(device, "sin", sin).copy_(sin)
        key = state.wanted
        if key not in self.captured:
            self._capture(key, state, kwargs)
        graphs = self.captured.get(key)
        return self._replay(graphs, state) if graphs else self._eager(state, kwargs)

    def _segment(self, segment, state, kwargs):
        key = str(segment.device)
        hidden = self.inputs[(key, "hidden")]
        embeddings = (self.inputs[(key, "cos")], self.inputs[(key, "sin")])
        outputs = {}
        for index in segment.layers:
            hidden = state.forwards[index](hidden, position_embeddings=embeddings, **kwargs)
            if isinstance(hidden, tuple):
                hidden = hidden[0]
            if index in state.wanted or index == segment.layers[-1]:
                outputs[index] = hidden
        return outputs

    def _next(self, segment, previous):
        if previous is not None:
            self.inputs[(str(segment.device), "hidden")].copy_(previous)

    def _eager(self, state, kwargs):
        results, previous = {}, None
        for segment in self.segments:
            self._next(segment, previous)
            outputs = self._segment(segment, state, kwargs)
            previous = outputs[segment.layers[-1]]
            results.update(outputs)
        self.stats["eager"] += 1
        return results

    def _replay(self, graphs, state):
        results, previous = {}, None
        for segment, captured in zip(self.segments, graphs):
            self._next(segment, previous)
            with torch.cuda.device(segment.device):
                captured.graph.replay()
            if captured.entries:  # GDN layers only
                state.transaction.entries.extend(captured.entries)
            for name, count in captured.counts.items():
                fastpath.counters[name] = fastpath.counters.get(name, 0) + count
            previous = captured.outputs[segment.layers[-1]]
            results.update(captured.outputs)
        self.stats["replays"] += 1
        return results

    def _capture(self, key, state, kwargs):
        sync(self.devices)
        started = time.perf_counter()
        if not self.pools:
            # The first capture since a release (a run's first verify, after its prefill): the prefill's
            # transients and the freed prompt features stay reserved by the caching allocator, and a
            # capture's private pool cannot use them. At B = 32 that left 9 MiB free on the drafter's card
            # (cb_s2_admit 35b_b32 dflash-admit, 2026-10-27). Return them first, outside any capture.
            torch.cuda.empty_cache()
        cache = state.view.cache
        # The warmups advance the conv windows (and the AR decode's recurrent states);
        # the replay must start from the step's.
        ar = ar_transaction(state.transaction, self.shape[1])
        windows = [(cache.layers[i].conv_states[0], cache.layers[i].conv_states[0].clone()) for i in self.gdn]
        if ar:
            windows += [(cache.layers[i].recurrent_states[0], cache.layers[i].recurrent_states[0].clone())
                        for i in self.gdn]
        recorder = _ARRecorder(cache, self) if ar else _Recorder(cache)
        saved = state.transaction, batch_gdn._active, dict(fastpath.counters)
        state.transaction = batch_gdn._active = recorder
        graphs, previous = [], None
        try:
            for segment in self.segments:
                device = segment.device
                self._next(segment, previous)
                if str(device) not in self.pools:
                    with torch.cuda.device(device):
                        self.streams.setdefault(str(device), torch.cuda.Stream())
                        self.pools[str(device)] = torch.cuda.graph_pool_handle()
                stream = self.streams[str(device)]
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.device(device), torch.cuda.stream(stream):
                    previous = self._segment(segment, state, kwargs)[segment.layers[-1]]
                    recorder.entries.clear()
                    before = dict(fastpath.counters)
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin(pool=self.pools[str(device)])
                    try:
                        outputs = self._segment(segment, state, kwargs)
                    finally:
                        graph.capture_end()
                torch.cuda.current_stream(device).wait_stream(stream)
                counts = {name: n - before.get(name, 0) for name, n in fastpath.counters.items()
                          if n != before.get(name, 0)}
                graphs.append(Graph(graph, outputs, list(recorder.entries), counts))
                recorder.entries.clear()
        except Exception as error:  # noqa: BLE001 -- recorded; this runner runs eagerly from now on
            self.failures[str(key)] = f"{type(error).__name__}: {error}"
            graphs = None
        finally:
            state.transaction, batch_gdn._active = saved[0], saved[1]
            fastpath.counters.clear()
            fastpath.counters.update(saved[2])
            for live, before_step in windows:
                live.copy_(before_step)
            del windows
            sync(self.devices)
        self.captured[key] = graphs
        self.stats["captures"] += 1
        self.stats["capture_s"] += time.perf_counter() - started


def step_kind(delta):
    """A step's verify under the runner, from its stats delta: 'captured', 'replay' or 'eager'."""
    if delta["captures"] and delta["replays"]:
        return "captured"
    return "replay" if delta["replays"] else "eager"


def execution(runner, steps, field="verify_graph"):
    """The run's ``verify_execution`` record from the steps' ``field`` and ``field + '_capture_s'``."""
    kinds = [s.get(field) for s in steps]
    return dict(path="rectangular", **runner.describe(),
                steps={kind: kinds.count(kind) for kind in ("replay", "captured", "eager")},
                captures=sum(s.get(f"{field}_capture_s", 0.0) > 0 for s in steps),
                capture_s=sum(s.get(f"{field}_capture_s", 0.0) for s in steps),
                capture_failures=dict(runner.failures),
                timing_policy=("each graph capture (eager warmup + capture of every device segment, between device "
                               "syncs) is subtracted from e2e_s, decode_s and the output timestamps; wall_* keep "
                               "the wall clock; the step that captures replays its new graph"))
