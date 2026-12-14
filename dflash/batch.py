"""Static multi-request DFlash. Each target/draft decode forward has global B rows.

Sequential unchunked prefill is common to AR and DFlash. Attention caches scatter
into preallocated storage; GDN verify is transactional: the state advances by
each row's accepted prefix only (batch_gdn). Finished rows remain in the
kernels, but never commit output (``scheduler='static'``).

``scheduler='evict'`` (CONTINUOUS_BATCHING.md, stage S1): after a step, when
the live rows fit a smaller bucket, they move to the front slots in place and
every per-row tensor is narrowed to that prefix; the next forwards run that
many rows. The bucket's spare slots keep finished rows, computed and frozen.

``scheduler='admit'`` (stage S2): ``run_batch(prompts, rows=B)`` fills B slots
with the first requests; the others wait in order, and at a step boundary each
slot whose request finished takes the next one (its prefill runs then, all
rows wait). Once nobody waits, finished rows leave as under 'evict'.
"""
from __future__ import annotations

import copy
import time
from contextlib import nullcontext

import torch
from torch.nn import functional as F
from transformers import DynamicCache

from .model import HiddenStateTap, _bound_sliding_layers, _decoder_layers, _raw_input_embeddings, _output_head
from .batch_attention import attach_paged_kv, page_capacity
from .rect_graphs import RectRunner, execution as graph_execution, step_kind as graph_step_kind
from . import batch_gdn, fastpath

SCHEDULERS = ('static', 'evict', 'admit')
# vLLM's default CUDA graph capture sizes up to 32: a finished row leaves the forwards
# when the live rows fit the next smaller size.
DEFAULT_EVICT_BUCKETS = (1, 2, 4, 8, 16, 24, 32)


def _mask(query_pos, key_pos, valid, causal, window):
    distance = query_pos[:, :, None] - key_pos[:, None, :]
    mask = valid[:, None, :].expand(-1, query_pos.shape[1], -1)
    if causal:
        mask = mask & (distance >= 0)
    if window is not None:
        mask = mask & (distance < window)
        if not causal:
            mask = mask & (distance > -window)
    return mask[:, None]


def attend(query, keys, values, used, maximum, *, causal, window, scale, meta):
    """Reference ragged SDPA; mask cache includes every semantic parameter."""
    q = query.shape[-2]
    used = used.to(query.device)
    key = (causal, window, q, maximum, str(query.device), tuple(used.tolist()))
    if key not in meta:
        kpos = torch.arange(maximum, device=query.device)[None].expand(query.shape[0], -1)
        qpos = used[:, None] - q + torch.arange(q, device=query.device)
        meta[key] = _mask(qpos, kpos, kpos < used[:, None], causal, window)
    out = F.scaled_dot_product_attention(query, keys[:, :maximum].transpose(1, 2),
        values[:, :maximum].transpose(1, 2), attn_mask=meta[key], scale=scale, enable_gqa=True)
    return out.transpose(1, 2)


class TargetCache(DynamicCache):
    """HF GDN state plus preallocated attention KV, indexed by per-row length.

    A sliding-window target layer (Gemma-4) keeps two windows of storage per
    row, not the whole sequence: tokens are appended at the row's stored
    length, and when a block no longer fits the last ``window - 1`` tokens
    move to the front (once per ~window committed tokens). Keys carry their
    rotary phase already, so the kernel only needs the stored order.
    """
    def __init__(self, config, lengths, capacity, *, flash_attention=True):
        super().__init__(config=config)
        self._configure(config, lengths, capacity, flash_attention)

    def _configure(self, config, lengths, capacity, flash_attention):
        self.lengths = list(lengths)
        self.capacity = page_capacity(capacity) if flash_attention else capacity
        self.flash_attention = flash_attention
        self.flash_metadata = {}
        self.query_width = 0
        self.write_lengths = list(lengths)
        # Write positions per (device, stored lengths, width), built once per
        # step: a host list sent per layer is a blocking copy per layer.
        self.write_positions = {}
        self.buffers = {}
        self.target_windows = [config.sliding_window if kind == 'sliding_attention' else None
                               for kind in getattr(config, 'layer_types', None) or ()]
        self.sliding_window = next((w for w in self.target_windows if w is not None), None)
        self.sliding_capacity = (min(self.capacity, page_capacity(2 * self.sliding_window))
                                 if self.sliding_window else None)
        # Tokens stored per row in every sliding layer, and the logical
        # lengths they correspond to.
        self.sliding_lengths = [0] * len(self.lengths)
        self.sliding_logical = list(lengths)

    def _window(self, layer_idx):
        return self.target_windows[layer_idx] if layer_idx < len(self.target_windows) else None

    def prepare(self, lengths, width):
        self.flash_metadata.clear()
        self.write_positions.clear()
        if self.sliding_capacity:
            keep = self.sliding_window - 1
            for row, (new, old) in enumerate(zip(lengths, self.sliding_logical)):
                stored = self.sliding_lengths[row] + new - old
                if stored + width > self.sliding_capacity:
                    for i, buffers in self.buffers.items():
                        if self._window(i) is not None:
                            for buf in buffers:
                                buf[row, :, :keep] = buf[row, :, stored-keep:stored].clone()
                    stored = keep
                self.sliding_lengths[row] = stored
            self.sliding_logical = list(lengths)
        self.lengths = list(lengths)
        self.write_lengths = list(lengths)
        self.query_width = width

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        b, h, q, d = key_states.shape
        sliding = self._window(layer_idx) is not None
        write = self.sliding_lengths if sliding else self.write_lengths
        if layer_idx not in self.buffers:
            self.buffers[layer_idx] = [torch.zeros((b, h, self.sliding_capacity if sliding else self.capacity, d),
                device=key_states.device, dtype=key_states.dtype) for _ in range(2)]
        key = (str(key_states.device), tuple(write), q)
        if key not in self.write_positions:
            self.write_positions[key] = (torch.tensor(write, device=key_states.device)[:, None]
                                         + torch.arange(q, device=key_states.device))
        indices = self.write_positions[key][:, None, :, None].expand(b, h, q, d)
        for dest, src in zip(self.buffers[layer_idx], (key_states, value_states)):
            dest.scatter_(2, indices, src)
        end = max(write) + q
        key, value = (t[:, :, :end] for t in self.buffers[layer_idx])
        attach_paged_kv(key, self.buffers[layer_idx], [n + q for n in write],
                        self.flash_metadata, "target", self.flash_attention)
        return key, value

    def get_seq_length(self, layer_idx=0):
        return max(self.lengths, default=0)

    def get_mask_sizes(self, query_length, layer_idx=0):
        return max(self.lengths, default=0) + query_length, 0

    def import_row(self, cache, row):
        """Copy a completed single-row prefill; never share recurrent storage."""
        for i, source in enumerate(cache.layers):
            if hasattr(source, 'keys') and source.keys is not None:
                sliding = self._window(i) is not None
                if i not in self.buffers:
                    _, h, _, d = source.keys.shape
                    self.buffers[i] = [torch.zeros((len(self.lengths), h, self.sliding_capacity if sliding else self.capacity, d),
                        device=source.keys.device, dtype=source.keys.dtype) for _ in range(2)]
                if sliding:
                    # The prefill cache holds the last window - 1 tokens only.
                    self.sliding_lengths[row] = source.keys.shape[-2]
                    self.sliding_logical[row] = self.lengths[row]
                for dest, src in zip(self.buffers[i], (source.keys, source.values)):
                    dest[row:row+1, :, :src.shape[-2]].copy_(src)
            if hasattr(source, 'recurrent_states'):
                dest = self.layers[i]
                for name in ('conv_states', 'recurrent_states'):
                    for k, tensor in getattr(source, name).items():
                        if tensor is None:
                            continue
                        if getattr(dest, name)[k] is None:
                            getattr(dest, name)[k] = tensor.new_zeros((len(self.lengths), *tensor.shape[1:]))
                        getattr(dest, name)[k][row:row+1].copy_(tensor)
                for name in ('is_conv_states_initialized', 'is_recurrent_states_initialized', 'has_previous_state', 'conv_kernel_size'):
                    setattr(dest, name, copy.copy(getattr(source, name)))
                dest.device, dest.dtype = source.device, source.dtype

    ROW_LISTS = ('lengths', 'write_lengths', 'sliding_lengths', 'sliding_logical')

    def compact(self, keep):
        """Keep rows ``keep`` (ascending): row ``keep[j]`` moves to slot ``j`` in
        place and every per-row tensor becomes a view of its first
        ``len(keep)`` rows. Nothing is allocated; the storage of the dropped
        slots stays reserved (no admit refills it yet)."""
        keep = list(keep)
        if keep != sorted(set(keep)) or not keep or keep[-1] >= len(self.lengths):
            raise ValueError(f'compact needs ascending distinct rows of {len(self.lengths)}, got {keep}')
        # keep[j] >= j, so a destination is never a later source.
        moves = [(dest, src) for dest, src in enumerate(keep) if dest != src]

        def narrow(tensor):
            for dest, src in moves:
                tensor[dest].copy_(tensor[src])
            return tensor[:len(keep)]

        for i, buffers in self.buffers.items():
            self.buffers[i] = [narrow(buf) for buf in buffers]
        for layer in self.layers:
            for name in ('conv_states', 'recurrent_states'):
                for k, tensor in (getattr(layer, name, None) or {}).items():
                    if tensor is not None:
                        getattr(layer, name)[k] = narrow(tensor)
        for name in self.ROW_LISTS:
            if getattr(self, name, None) is not None:
                setattr(self, name, [getattr(self, name)[i] for i in keep])
        self.flash_metadata.clear()
        self.write_positions.clear()

    def masks(self, device, layer_types, window=None):
        if self.flash_attention and torch.device(device).type == 'cuda':
            return {kind: None for kind in layer_types}
        if self.sliding_capacity:
            raise NotImplementedError('sliding-window target layers need the paged CUDA path')
        q = self.query_width
        positions = torch.tensor(self.lengths, device=device)[:, None] + torch.arange(q, device=device)
        kpos = torch.arange(max(self.lengths)+q, device=device)[None].expand(len(self.lengths), -1)
        valid = kpos < torch.tensor(self.lengths, device=device)[:, None] + q
        result = {'linear_attention': None}
        for kind in set(layer_types):
            if kind != 'linear_attention':
                result[kind] = _mask(positions, kpos, valid, True, window if kind == 'sliding_attention' else None)
        return result


class DraftCache(TargetCache):
    """Conditioning KV; sliding layers keep two windows of storage per row.

    Noise entries are temporary and overwritten next call; only context enters
    the persistent history. Each row's history is contiguous and followed by
    its noise, so attention reads the storage in place: there is no ring to
    linearize, and a steady step writes all rows with two scatters per tensor.
    When a row's block no longer fits, its last ``window`` tokens move to the
    front (once per ~window committed tokens).
    """
    def __init__(self, config, lengths, capacity, *, flash_attention=True):
        super().__init__(config, [0] * len(lengths), capacity, flash_attention=flash_attention)
        self.windows = [config.sliding_window if k == 'sliding_attention' else None
                        for k in config.layer_types]
        self.views = {}
        self.scratch = {}  # no longer used; read by the profiler's memory split
        self.stored = [0] * len(lengths)  # history tokens per row in every sliding layer
        self.bulk = False

    ROW_LISTS = (*TargetCache.ROW_LISTS, 'stored', 'base', 'context_lengths')

    def compact(self, keep):
        super().compact(keep)
        self.views.clear()

    def import_context(self, source, row):
        """Copy the history of a one-row DraftCache after its first, prompt-sized call
        into ``row`` (scheduler 'admit'): every full layer's ``0 .. context`` and every
        sliding layer's stored window. Its noise entries are temporary and not copied."""
        if not self.buffers:
            raise RuntimeError('a row joins the drafter history after the batch\'s first draft call')
        for i, buffers in source.buffers.items():
            n = source.stored[0] if self.windows[i] else source.lengths[0] + source.context_lengths[0]
            for dest, src in zip(self.buffers[i], buffers):
                dest[row, :, :n].copy_(src[0, :, :n])
        self.stored[row] = source.stored[0]

    def _sliding_capacity(self, window):
        # Two windows (+ a block of context and noise) of storage per row. A request shorter than that keeps its
        # whole history, whose last calls need the context and noise past the sequence's own capacity: room for
        # 2 * (query width + 1) more (the cap was then the sequence, and the call near the end did not fit).
        return min(page_capacity(self.capacity + 2 * (self.query_width + 1)),
                   page_capacity(2 * (window + self.query_width)))

    def prepare_context(self, starts, context_lengths, context_width, width):
        self.lengths = list(starts)
        self.context_lengths = list(context_lengths)
        self.context_width = context_width
        self.query_width = width
        self.views.clear()
        self.flash_metadata.clear()
        window = next((w for w in self.windows if w is not None), None)
        if window is None:
            return
        capacity = self._sliding_capacity(window)
        # A context wider than the spare room is a prompt: each row keeps its
        # last window, written row by row (first call only).
        self.bulk = window + context_width + width > capacity
        if self.bulk and any(self.stored) and max(self.stored) + context_width + width <= capacity:
            # Storage below two windows (a short request: capacity = its whole sequence, under the window): a
            # later call is no prompt; its context appends to the history, which still fits (no move to front).
            self.bulk = False
        if self.bulk:
            if any(self.stored):
                raise ValueError('a prompt-sized context must be the first draft call')
            self.base = [0] * len(starts)
            self.stored = [min(n, min(capacity - width, window)) for n in context_lengths]
            return
        for row, stored in enumerate(self.stored):
            if stored + context_width + width > capacity:
                for i, buffers in self.buffers.items():
                    if self.windows[i]:
                        for buf in buffers:
                            buf[row, :, :window] = buf[row, :, stored-window:stored].clone()
                self.stored[row] = window
        self.base = self.stored.copy()
        self.stored = [n + k for n, k in zip(self.stored, context_lengths)]

    def update(self, keys, values, layer_idx, *args, **kwargs):
        b, h, _, d = keys.shape
        device = keys.device
        window = self.windows[layer_idx]
        ctx, q = self.context_width, self.query_width
        if layer_idx not in self.buffers:
            capacity = self._sliding_capacity(window) if window else self.capacity
            self.buffers[layer_idx] = [keys.new_zeros((b, h, capacity, d)) for _ in range(2)]
        buffers = self.buffers[layer_idx]
        if window:
            base, history = self.base, self.stored
        else:
            base = self.lengths
            history = [s + c for s, c in zip(self.lengths, self.context_lengths)]
        used = [n + q for n in history]
        if window and self.bulk:
            for row, (length, take) in enumerate(zip(self.context_lengths, history)):
                for buf, src in zip(buffers, (keys, values)):
                    buf[row, :, :take] = src[row, :, length-take:length]
        else:
            # Context columns past a row's own count land where its noise (or
            # nothing that is read) goes next; the noise scatter runs second.
            positions = torch.tensor(base, device=device)[:, None] + torch.arange(ctx, device=device)
            index = positions[:, None, :, None].expand(b, h, ctx, d)
            for buf, src in zip(buffers, (keys, values)):
                buf.scatter_(2, index, src[:, :, :ctx])
        noise_pos = torch.tensor(history, device=device)[:, None] + torch.arange(q, device=device)
        index = noise_pos[:, None, :, None].expand(b, h, q, d)
        for buf, src in zip(buffers, (keys, values)):
            buf.scatter_(2, index, src[:, :, ctx:])
        end = max(used)
        key, value = (buf[:, :, :end] for buf in buffers)
        attach_paged_kv(key, buffers, used, self.flash_metadata, "draft", self.flash_attention)
        if not hasattr(key, '_dflash_paged_kv'):
            offsets = torch.arange(end, device=device)[None].expand(b, -1)
            self.views[layer_idx] = (offsets, offsets < torch.tensor(used, device=device)[:, None], noise_pos)
        return key, value

    def attention_mask(self, query, key, *, causal, window, layer_idx):
        if hasattr(key, '_dflash_paged_kv'):
            return None
        kpos, valid, qpos = self.views[layer_idx]
        return _mask(qpos, kpos, valid, causal, window)


class GDNTransaction:
    """Reference rollback (``gdn_rollback='replay'``): snapshot the states,
    then re-run the whole mixer over the accepted prefix. Kept to check
    batch_gdn against; it is several times the cost of the verify itself."""
    def __init__(self, target, cache):
        self.cache = cache
        self.entries = []
        self.handles = []
        config = getattr(target.config, 'text_config', target.config)
        for i, layer in enumerate(_decoder_layers(target, config.num_hidden_layers)):
            mixer = getattr(layer, 'linear_attn', None)
            if mixer is not None:
                self.handles.append(mixer.register_forward_pre_hook(self._capture(i), with_kwargs=True))

    def _capture(self, index):
        def hook(module, args, kwargs):
            state = self.cache.layers[index]
            saved = {name: {k: v.clone() for k,v in getattr(state, name).items() if v is not None}
                     for name in ('conv_states', 'recurrent_states')}
            hidden = args[0] if args else kwargs['hidden_states']
            self.entries.append((module, state, hidden, saved))
        return hook

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def restore_replay(self, kept):
        self.close()
        for module, state, hidden, saved in self.entries:
            if all(n in (0, hidden.shape[1]) for n in kept):
                for name, tensors in saved.items():
                    for k, old in tensors.items():
                        now = getattr(state, name)[k]
                        active = torch.tensor([n > 0 for n in kept], device=now.device)
                        now.copy_(torch.where(active.view(-1, *([1]*(now.ndim-1))), now, old))
                continue
            for name, tensors in saved.items():
                for k, v in tensors.items():
                    getattr(state, name)[k].copy_(v)
            # Replay all B rows in each mixer call. Freeze rows once their
            # accepted prefix ends; padding computation remains measurable.
            for offset in range(max(kept, default=0)):
                before = {name: {k: v.clone() for k,v in getattr(state, name).items() if v is not None}
                          for name in ('conv_states', 'recurrent_states')}
                module(hidden_states=hidden[:, offset:offset+1], cache_params=self.cache)
                for name, tensors in before.items():
                    for k, old in tensors.items():
                        now = getattr(state, name)[k]
                        active = torch.tensor([n > offset for n in kept], device=now.device)
                        now.copy_(torch.where(active.view(-1, *([1]*(now.ndim-1))), now, old))
        self.entries.clear()


def sync():
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


def per_request(slots, values, requests, fill):
    """Per-slot ``values`` as a list per request; ``fill`` for requests not in a slot."""
    out = [fill] * requests
    for slot, request in enumerate(slots):
        out[request] = values[slot]
    return out


class BatchEngine:
    """``verify_graphs`` runs the decoder layers of the DFlash verify, or of the
    AR decode step, by CUDA graphs (``rect_graphs.RectRunner``). A capture runs
    between device syncs and is subtracted from ``decode_s`` and the
    timestamps; ``wall_*`` keep it. ``ar_moe_path`` (AR only; None: the
    threshold rule) forces the expert path of the AR decode steps.

    ``scheduler``: 'static' (finished rows computed and frozen), 'evict'
    (finished rows leave the forwards at ``evict_buckets`` sizes; None: at
    every size) or 'admit' (a finished row's slot takes the next waiting
    request; with nobody waiting, as 'evict'). A new physical batch size
    re-captures the verify graphs, and that capture is excluded like the
    first one; an admission keeps the size and the graphs."""
    def __init__(self, target, draft=None, *, eos_ids=(), draft_stages=False, observer=None,
                 flash_attention=True, gdn_rollback='prefix', verify_graphs=False, ar_moe_path=None,
                 scheduler='static', evict_buckets=None):
        if gdn_rollback not in batch_gdn.MODES:
            raise ValueError(f'gdn_rollback must be one of {batch_gdn.MODES}')
        if scheduler not in SCHEDULERS:
            raise ValueError(f'scheduler must be one of {SCHEDULERS}, got {scheduler!r}')
        if evict_buckets is not None and (not evict_buckets or min(evict_buckets) < 1):
            raise ValueError(f'evict_buckets must be positive sizes or None, got {evict_buckets!r}')
        self.scheduler = scheduler
        self.evict_buckets = tuple(sorted(set(evict_buckets))) if evict_buckets is not None else None
        self.target, self.draft = target, draft
        self.eos_ids = list(eos_ids or [])
        self.observer = observer
        self.flash_attention = flash_attention
        if flash_attention:
            # Register the dispatcher even when a caller bypassed arch.loader.
            from .fastpath import _sdpa_dispatch, ALL_ATTENTION_FUNCTIONS
            ALL_ATTENTION_FUNCTIONS['sdpa'] = _sdpa_dispatch
        self.config = getattr(target.config, 'text_config', target.config)
        self.gdn_rollback = gdn_rollback if 'linear_attention' in getattr(self.config, 'layer_types', ()) else None
        if self.gdn_rollback in ('prefix', 'snapshot'):
            batch_gdn.install()
        self.device = target.get_input_embeddings().weight.device
        self.draft_device = next(draft.parameters()).device if draft is not None else self.device
        if verify_graphs and not flash_attention:
            raise ValueError('verify graphs replay the paged flash path')
        self.rect = RectRunner(target, self.config, range(self.config.num_hidden_layers)) if verify_graphs else None
        if ar_moe_path is not None and ar_moe_path not in fastpath.MOE_PATHS:
            raise ValueError(f'ar_moe_path must be one of {fastpath.MOE_PATHS}, got {ar_moe_path!r}')
        self.ar_moe_path = ar_moe_path

    def phase(self, name, **metadata):
        return self.observer.phase(name, **metadata) if self.observer else nullcontext()

    def choose(self, logits, natural):
        if not natural and self.eos_ids:
            logits = logits.clone()
            logits[..., self.eos_ids] = -float('inf')
        return logits.argmax(-1)

    def _evict_rows(self, slots, active, floor=1):
        """The slots to keep (ascending) once the live rows fit a smaller bucket, else None.
        A bucket larger than the live count keeps the lowest finished slots as its spare
        rows (computed and frozen), which also moves the fewest rows. ``floor``: never
        fewer rows (``_graph_floor``)."""
        live = [i for i, row in enumerate(slots) if active[row]]
        size = (len(live) if self.evict_buckets is None else
                min((n for n in self.evict_buckets if n >= len(live)), default=len(slots)))
        size = max(size, floor)
        if size >= len(slots):
            return None
        spare = [i for i, row in enumerate(slots) if not active[row]][:size - len(live)]
        return sorted(live + spare)

    @staticmethod
    def _graph_floor(rect, width, rows):
        """The fewest rows whose ``[rows, width]`` verify the graphs can capture. On a MoE
        stack a call below the dispatch threshold takes the small expert path, whose
        ``torch.unique`` syncs the host: no graph (Qwen3.5-35B, top-8, threshold 256
        pairs: 1 row x 16 = 128 pairs). Evict keeps a finished row as a spare instead."""
        if rect is None or not rect.graphs or rect.top_k is None:
            return 1
        return next((n for n in range(1, rows + 1) if fastpath.moe_path(n * width, rect.top_k) == 'fused'), rows)

    def _admit(self, request, prompt, slot, cache, dc, tap, *, natural_eos, max_new_tokens, block_size, capacity,
               clock):
        """Scheduler 'admit': prefill ``request`` into the free ``slot`` between two steps.

        The target prefill is the sequential one of the first rows; its KV and
        GDN state are copied into the slot's storage in place (the verify
        graphs keep their addresses). With a drafter, the prompt features go
        through the drafter's first, prompt-sized call for this row alone
        (``_import_context``); the next step drafts the row with the others,
        with no new context. Returns (first token, active, first-token time,
        prefill seconds, drafter-context seconds), each part between syncs."""
        sync()
        started = time.perf_counter()
        pc = _bound_sliding_layers(DynamicCache(config=self.config))
        with self.phase('admit_prefill', request=request):
            with tap if tap else nullcontext():
                out = self.target(input_ids=prompt.to(self.device)[None], past_key_values=pc,
                                  use_cache=True, logits_to_keep=1)
                selected = tap.states() if tap else None
            first = int(self.choose(out.logits[:, -1], natural_eos).item())
        stamp = clock()
        cache.lengths[slot] = len(prompt)
        with self.phase('cache_import', request=request):
            cache.import_row(pc, slot)
        del pc, out
        active = max_new_tokens > 1 and not (natural_eos and first in self.eos_ids)
        sync()
        prefilled = time.perf_counter()
        if dc is not None and active:
            with self.phase('admit_context', request=request):
                self._import_context(dc, slot, torch.cat(selected, dim=-1), first, block_size, capacity)
            sync()
        del selected
        return first, active, stamp, prefilled - started, time.perf_counter() - prefilled

    def _draft_width(self, width):
        """The drafter's query width for a verify block of ``width``: native DSpark
        (``sample_from_anchor``) reads the anchor and width - 2 masks and every query
        row predicts the next token; DFlash-layout drafters read the whole block."""
        return width - 1 if getattr(self.draft, 'sample_from_anchor', False) else width

    def _noise(self, ids):
        embed = getattr(self.draft, 'noise_embedding', None)
        return embed(self.target, ids) if embed is not None else _raw_input_embeddings(self.target, ids)

    def _import_context(self, dc, slot, feature, anchor, width, capacity):
        """The drafter's first call for one row (prompt features + [anchor, mask...]) in a
        one-row DraftCache, whose history then moves into ``slot`` of ``dc``. The
        context K/V are k_proj/v_proj of the projected features only, so they are
        the values the batched first call would have stored for this row. The call's
        drafts are not used."""
        length = feature.shape[1]
        width = self._draft_width(width)
        single = DraftCache(self.draft.config, [length], capacity, flash_attention=self.flash_attention)
        block = torch.full((1, width), self.draft.mask_token_id, device=self.draft_device, dtype=torch.long)
        block[0, 0] = anchor
        single.prepare_context([0], [length], length, width)
        positions = torch.arange(length + width, device=self.draft_device)[None]
        self.draft(target_hidden=feature, noise_embedding=self._noise(block),
                   position_ids=positions, past_key_values=single, use_cache=True)
        dc.import_context(single, slot)

    # How the first B rows enter the drafter. 'batched': their prompt features wait in one padded
    # [B, longest prompt, taps x H] buffer on the drafter's device for the first, prompt-sized draft call
    # of all rows at step 0. 'per-row': each row goes through that first call alone right after its
    # prefill (_import_context, as an admitted row), so neither the buffer nor a batched prompt-sized
    # drafter forward exists; step 0 drafts every row with no new context. Its first calls then count
    # in the prefill, not in decode_s. Large B (the drafter card's limit at 8k prompts) needs 'per-row'.
    FIRST_DRAFT = ('batched', 'per-row')
    first_draft = 'batched'

    def _row_first_draft(self, dc, slot, feature, anchor, block_size, capacity, rows):
        """'per-row' fill: the row's first draft call alone, into ``slot`` of ``dc``. At the first row the batch
        cache's buffers are made by one throwaway call of every row with a zero-length context column (the
        normal update path: the shapes, dtype and devices of a batched first call); each import overwrites
        its row's history."""
        self.fill_draft_calls += 1 if dc.buffers else 2  # drafter forwards outside the steps (coverage checks)
        if not dc.buffers:
            qw = self._draft_width(block_size)
            dc.prepare_context([0] * rows, [0] * rows, 1, qw)
            block = torch.full((rows, qw), self.draft.mask_token_id, device=self.draft_device, dtype=torch.long)
            positions = torch.cat((torch.zeros(1, dtype=torch.long), torch.arange(qw)))[None].expand(rows, -1)
            self.draft(target_hidden=feature.new_zeros((rows, 1, feature.shape[-1])),
                       noise_embedding=self._noise(block), position_ids=positions.to(self.draft_device),
                       past_key_values=dc, use_cache=True)
        self._import_context(dc, slot, feature, anchor, block_size, capacity)

    def _check_rows(self, prompts, rows):
        """The physical batch: every prompt (``rows`` None) or, under 'admit', ``rows`` slots."""
        if rows is None:
            return len(prompts)
        if self.scheduler != 'admit' and rows != len(prompts):
            raise ValueError('fewer rows than requests needs the admit scheduler')
        if not 1 <= rows <= len(prompts):
            raise ValueError(f'rows must be in [1, {len(prompts)}], got {rows}')
        return rows

    @torch.inference_mode()
    def run_batch(self, prompts, max_new_tokens, block_size=16, *, natural_eos=False, rows=None):
        """``rows`` (scheduler 'admit'): the slots; ``prompts`` beyond them wait in order
        and take a slot freed by a finished request at the next step boundary."""
        if not prompts or max_new_tokens < 1 or block_size < 1:
            raise ValueError('nonempty prompts, positive output cap and block required')
        if block_size > 1 and self.draft is None:
            raise ValueError('DFlash requires a matching drafter')
        n = len(prompts)
        b = self._check_rows(prompts, rows)
        if min(len(p) for p in prompts) < 1:
            raise ValueError('empty prompt')
        capacity = max(len(p) for p in prompts) + max_new_tokens + block_size
        cache = TargetCache(self.config, [len(p) for p in prompts[:b]], capacity, flash_attention=self.flash_attention)
        dc = (DraftCache(self.draft.config, [len(p) for p in prompts[:b]], capacity, flash_attention=self.flash_attention)
              if block_size > 1 else None)
        tap = HiddenStateTap(self.target, self.draft.target_layer_ids,
                            self.config.num_hidden_layers, self.draft_device) if dc else None
        tokens, stamps, kept_log = [[] for _ in prompts], [[] for _ in prompts], [[] for _ in prompts]
        active = [False] * n
        hidden = None
        if self.first_draft not in self.FIRST_DRAFT:
            raise ValueError(f'first_draft must be one of {self.FIRST_DRAFT}')
        per_row = self.first_draft == 'per-row' and dc is not None
        self.fill_draft_calls = 0
        feature_shape = None
        # Slot i holds request slots[i]. The first B requests fill the slots; under 'admit' the
        # rest wait in ``queue``, and a request that ends at its prefill gives its slot to the next.
        queue = list(range(n))
        slots = []
        sync()
        started = time.perf_counter()
        for slot in range(b):
            while True:
                row = queue.pop(0)
                prompt = prompts[row]
                pc = _bound_sliding_layers(DynamicCache(config=self.config))
                with self.phase('target_prefill', request=row):
                    with tap if tap else nullcontext():
                        out = self.target(input_ids=prompt.to(self.device)[None], past_key_values=pc,
                                          use_cache=True, logits_to_keep=1)
                        selected = tap.states() if tap else None
                    first = int(self.choose(out.logits[:, -1], natural_eos).item())
                now = time.perf_counter() - started
                tokens[row].append(first)
                stamps[row].append(now)
                active[row] = max_new_tokens > 1 and not (natural_eos and first in self.eos_ids)
                cache.lengths[slot] = len(prompt)
                with self.phase('cache_import', request=row):
                    cache.import_row(pc, slot)
                feature = None
                if selected and per_row:
                    feature = torch.cat(selected, dim=-1)
                    feature_shape = (feature.shape[-1], feature.dtype)
                    if active[row]:
                        with self.phase('first_draft_row', request=row):
                            self._row_first_draft(dc, slot, feature, first, block_size, capacity, b)
                elif selected:
                    with self.phase('hidden_capture_projection', request=row):
                        feature = torch.cat(selected, dim=-1)
                        # The padded batch is allocated at the first row and filled row by row, so the
                        # prompt-sized features never exist twice (a list of every row plus the padded
                        # copy was the drafter device's peak, ~2 x B x prompt x feature width).
                        if hidden is None:
                            hidden = feature.new_zeros((b, max(len(p) for p in prompts), feature.shape[-1]))
                        hidden[slot, :feature.shape[1]].copy_(feature[0])
                if self.observer:
                    self.observer.memory(cache, dc, selected, feature, None, phase='prefill_resident')
                del pc, out, selected, feature
                if active[row] or self.scheduler != 'admit' or not queue:
                    break
            slots.append(row)
        sync()
        prefill_done = time.perf_counter() - started
        # From here the decode state is per slot; the step records stay per request (n entries).
        lengths = [len(prompts[r]) for r in slots]
        feature_lengths = lengths.copy()
        draft_starts = [0] * b
        if per_row and feature_shape is not None:
            # Every prompt is in the drafter's history already (as after an admission): step 0 drafts
            # with one zero-length context column.
            hidden = torch.zeros((b, 1, feature_shape[0]), dtype=feature_shape[1], device=self.draft_device)
            feature_lengths = [0] * b
            draft_starts = lengths.copy()
        request_lengths, request_draft = [len(p) for p in prompts], [0] * n
        compactions, admissions = [], []
        admit_prefill = 0.0  # target prefills of admitted requests: prefill, kept out of decode_s
        steps = []
        step = 0
        first_commit = None
        rect = self.rect
        if rect is not None:
            rect.release()  # graphs of an earlier run hold its cache's addresses
        captured = 0.0  # verify graph captures, kept out of decode_s and the timestamps
        clock = lambda: time.perf_counter() - started - captured  # noqa: E731
        while True:
            if queue and step > 0:
                # Admit: each free slot takes the next waiting request (the drafter's history exists
                # from the first step on, so the first admission waits for it).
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
                        feature_lengths[i] = 0  # its prompt is in the drafter's history already
            if not any(active[r] for r in slots):
                break
            floor = self._graph_floor(rect, block_size, len(slots))
            keep = (self._evict_rows(slots, active, floor)
                    if self.scheduler != 'static' and not queue and step > 0 else None)
            if keep is not None:
                # Device syncs around the move so that compact_s is its GPU time; the move
                # stays inside decode_s (it is the scheduler's own cost).
                sync()
                moved = time.perf_counter()
                rows_before = len(slots)
                with self.phase('evict_compact'):
                    cache.compact(keep)
                    lengths = [lengths[i] for i in keep]
                    if dc:
                        dc.compact(keep)
                        hidden = hidden.index_select(0, torch.tensor(keep, device=hidden.device))
                        feature_lengths = [feature_lengths[i] for i in keep]
                        draft_starts = [draft_starts[i] for i in keep]
                    if rect is not None:
                        # The next verify captures at the new size. A dropped graph's pool stays
                        # reserved, and a capture cannot return cache to the driver, so with a
                        # capture per size (exact: ~15 per group) the reserve grew ~0.3 GiB per
                        # capture until one ran out (queue/smoke/cb_graph_pool_check). Drop the old
                        # graphs and return their pools here, outside any capture.
                        rect.release()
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
            width = block_size
            rows = len(slots)
            live = [active[r] for r in slots]
            anchor = [tokens[r][-1] for r in slots]
            block = torch.full((rows, width), self.draft.mask_token_id if dc else 0,
                               device=self.draft_device, dtype=torch.long)
            block[:, 0] = torch.tensor(anchor, device=self.draft_device)
            positions = torch.tensor(lengths, device=self.draft_device)[:, None] + torch.arange(width, device=self.draft_device)
            if dc:
                with self.phase('first_draft' if step == 0 else 'draft'):
                    qw = self._draft_width(width)
                    dc.prepare_context(draft_starts, feature_lengths, hidden.shape[1], qw)
                    ctxpos = torch.tensor(draft_starts, device=self.draft_device)[:,None] + torch.arange(hidden.shape[1], device=self.draft_device)
                    dh = self.draft(target_hidden=hidden,
                        noise_embedding=self._noise(block[:, :qw]),
                        position_ids=torch.cat((ctxpos, positions[:, :qw]), -1), past_key_values=dc, use_cache=True)
                    propose = getattr(self.draft, 'propose_block', None)
                    if propose is not None:
                        # DSpark / DFlash2: the drafter's own head and sequential selection (greedy;
                        # EOS is never banned from the drafts, as --output-policy natural).
                        if not natural_eos:
                            raise ValueError('DSpark / DFlash2 drafting supports --output-policy natural only')
                        logits = None
                        block[:,1:] = propose(dh[:, qw - (width - 1):], block[:, 0], _output_head(self.target))
                    else:
                        logits = self.draft.compute_logits(dh[:,1:].to(_output_head(self.target).weight.device), _output_head(self.target))
                        block[:,1:] = self.choose(logits, natural_eos).to(self.draft_device)
                    del dh, logits
                    # Conditioning has entered the draft KV. Match the
                    # current single-request path's prefill-buffer release.
                    hidden = None
                draft_starts = lengths.copy()
            cache.prepare(lengths, width)
            if self.gdn_rollback in ('prefix', 'snapshot'):
                transaction = batch_gdn.GDNPrefixTransaction(cache, mode=self.gdn_rollback,
                    deferred=bool(dc), lengths=None if dc else list(map(int, live)))
            elif self.gdn_rollback and (dc or not all(live)):
                transaction = GDNTransaction(self.target, cache)
            else:
                transaction = None
            # The AR override first: the runner's capturability reads the expert path.
            moe = fastpath.forced_moe_path(self.ar_moe_path) if not dc and self.ar_moe_path else nullcontext()
            graphs = (rect.verify(cache, transaction, width, tap.layer_ids if tap else ())
                      if rect is not None else nullcontext())
            graph_before = dict(rect.stats) if rect is not None else None
            try:
                with self.phase('target_verify' if dc else 'ar_decode'):
                    with moe, transaction if self.gdn_rollback in ('prefix', 'snapshot') else nullcontext(), \
                            tap if tap else nullcontext(), graphs:
                        out = self.target(input_ids=block.to(self.device), position_ids=positions.to(self.device),
                            attention_mask=cache.masks(self.device, self.config.layer_types,
                                getattr(self.config, 'sliding_window', None)),
                            past_key_values=cache, use_cache=True)
                        selected = tap.states() if tap else None
                graph_step = None
                if rect is not None:
                    graph_step = {k: rect.stats[k] - graph_before[k] for k in graph_before}
                    captured += graph_step['capture_s']  # one-time capture, kept out of the decode time
                with self.phase('sampling'):
                    posterior = self.choose(out.logits, natural_eos).to(self.draft_device)
                    matches = (block[:,1:] == posterior[:,:-1]).int().cumprod(-1).sum(-1).tolist()
                    block_cpu, post_cpu = block.tolist(), posterior.tolist()
            finally:
                if isinstance(transaction, GDNTransaction):
                    transaction.close()
            # Anchor was committed by prefill/previous step. Commit only new
            # accepted drafts plus correction/bonus, clipped by EOS and cap.
            # kept: per slot (cache, GDN commit); the other lists per request (records).
            kept, active_before = [], active.copy()
            accepted, committed, proposed, bonuses, request_kept = ([0] * n for _ in range(5))
            commit_time = time.perf_counter() - started - captured
            for i, row in enumerate(slots):
                if not active[row]:
                    kept.append(0)
                    continue
                count = 0
                accepted_here = 0
                candidates = block_cpu[i][1:matches[i]+1] + [post_cpu[i][matches[i]]]
                for j, token in enumerate(candidates):
                    if len(tokens[row]) == max_new_tokens:
                        break
                    tokens[row].append(token); stamps[row].append(commit_time)
                    count += 1
                    accepted_here += int(j < matches[i])
                    if natural_eos and token in self.eos_ids:
                        break
                # Cache prefix includes old anchor and newly accepted draft
                # inputs; leave the final committed output as the next anchor.
                retained = count
                kept.append(retained)
                kept_log[row].append(retained)
                request_kept[row] = retained
                accepted[row], committed[row], proposed[row] = accepted_here, count, width - 1
                bonuses[row] = count - accepted_here
                active[row] = len(tokens[row]) < max_new_tokens and not (natural_eos and tokens[row][-1] in self.eos_ids)
            if first_commit is None:
                first_commit = commit_time
            if self.observer:
                self.observer.committed(step, request_kept, width, active_before)
                self.observer.memory(cache, dc, selected, hidden if dc else None, transaction,
                                     phase='verify_before_rollback')
            with self.phase('rollback_replay'):
                if isinstance(transaction, GDNTransaction):
                    transaction.restore_replay(kept)
                elif transaction and transaction.deferred:
                    transaction.commit(kept)
            with self.phase('cache_update'):
                if dc:
                    hidden = torch.cat(selected, -1)
                    feature_lengths = kept.copy()
                lengths = [length+k for length,k in zip(lengths, kept)]
                cache.lengths = lengths.copy()
            if self.observer:
                self.observer.memory(cache, dc, selected, hidden if dc else None, transaction)
            for i, row in enumerate(slots):
                request_lengths[row] = lengths[i]
                if dc:
                    request_draft[row] = draft_starts[i]
            steps.append(dict(step=step, active_rows=active_before, proposed=proposed, accepted=accepted,
                committed=committed, correction_or_bonus=bonuses, kept=request_kept,
                active_after=active.copy(), output_lengths=list(map(len,tokens)),
                target_logical_lengths=request_lengths.copy(),
                draft_logical_lengths=request_draft.copy() if dc else None,
                nominal_verify_width=width, actual_verify_tokens=rows*width,
                active_verify_tokens=sum(live)*width,
                padding_tokens=(rows-sum(live))*width,
                rejected_or_uncommitted_input_tokens=sum(width-k for k,a in zip(kept,live) if a),
                ghost_committed_tokens=0, commit_s=commit_time))
            if dc:
                steps[-1]['raw_acceptance'] = per_request(slots, [m if a else None for m, a in zip(matches, live)], n,
                                                          None)
            if graph_step is not None:
                steps[-1]['wall_commit_s'] = commit_time + captured
                steps[-1].update(verify_graph=graph_step_kind(graph_step), verify_graph_capture_s=graph_step['capture_s'])
            if self.scheduler != 'static':
                steps[-1].update(physical_rows=rows, slot_requests=slots.copy())
            del out, selected, posterior, transaction
            step += 1
        sync()
        wall = time.perf_counter()-started
        if rect is not None:
            rect.release()
        end = wall-captured
        decode = end-prefill_done-admit_prefill
        total = sum(map(len,tokens))
        result = dict(tokens=tokens, kept=kept_log, steps=steps,
            e2e_s=end, decode_s=decode, prefill_s=prefill_done,
            ttft_s=[s[0] for s in stamps], first_speculative_commit_s=first_commit if dc else None,
            request_latency_s=[s[-1] for s in stamps],
            tpot_s=[(s[-1]-s[0])/(len(s)-1) if len(s)>1 else None for s in stamps],
            committed_output_tokens=total, decode_committed_output_tokens=total-n,
            output_tok_s=total/end, decode_tok_s=(total-n)/decode if decode>0 else None,
            batch_decode_throughput_all_output_tok_s=total/decode if decode>0 else None,
            input_lengths=[len(p) for p in prompts],
            output_timestamps_s=stamps, prefill_policy='sequential_unchunked',
            cache_policy='preallocated_scatter; draft_sliding_ring; GDN_' + {
                'prefix': 'fused_recurrent_accepted_prefix', 'snapshot': 'fused_recurrent_state_snapshots',
                'replay': 'snapshot_mixer_replay', None: 'none'}[self.gdn_rollback],
            gdn_rollback=self.gdn_rollback,
            static_finished_rows='computed_and_frozen' if self.scheduler == 'static' else 'evicted',
            attention_backend='flash_paged' if self.flash_attention and self.device.type == 'cuda' else 'masked_sdpa')
        if self.scheduler != 'static':
            # Absent under static, so earlier records keep their fields.
            result.update(self._scheduler_fields(b, n, compactions, admissions, admit_prefill))
        if not dc:
            result['ar_moe_path'] = self.ar_moe_path
        if rect is not None:
            result.update(verify_execution=graph_execution(rect, steps), wall_e2e_s=wall,
                          wall_decode_s=wall-prefill_done)
        result['first_draft'] = dict(mode=self.first_draft, fill_draft_calls=self.fill_draft_calls)
        return result

    def _scheduler_fields(self, rows, requests, compactions, admissions, admit_prefill):
        out = dict(scheduler=self.scheduler, cb_effects=dict(evict=True, admit=self.scheduler == 'admit'),
                   evict_buckets=list(self.evict_buckets) if self.evict_buckets is not None else 'exact',
                   compactions=compactions)
        if self.scheduler == 'admit':
            out.update(slots=rows, requests=requests, admissions=admissions, admit_prefill_s=admit_prefill,
                       admit_context_s=sum(a['context_s'] for a in admissions),
                       admit_timing_policy=('prefill_s: the first slots; admit_prefill_s: each admitted request\'s '
                                            'target prefill and cache import (between syncs), kept out of decode_s '
                                            'like prefill_s; its drafter context call (admit_context_s) stays in '
                                            'decode_s, as the batch\'s first draft does; e2e_s = prefill_s + '
                                            'admit_prefill_s + decode_s'))
        return out
