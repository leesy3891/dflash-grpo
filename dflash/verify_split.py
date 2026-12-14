"""Split verify: the first ``L_e`` target layers see the whole block, the rest
see only each row's retained prefix, packed.

The model's own forward still runs end to end -- embedding, rotary tables,
the first ``L_e`` decoder layers on the usual ``[B, q]`` block, the final norm
and the output head -- so the front of the stack is the baseline's code and
kernels. Scoped hooks reroute the decoder layers from ``L_e`` on:

* the first of them gathers the retained tokens of every row into one packed
  ``[1, T, H]`` sequence (``T = sum(widths)``), which the remaining layers,
  the final norm and the head process as is: their GEMMs, MLP and MoE see
  ``T`` tokens, not ``B * q``;
* rotary tables and positions are gathered the same way, so a token keeps its
  original absolute position;
* attention writes the new K/V of the packed tokens at their row's position
  in the same preallocated storage (``PackedCacheView``) and attends with
  per-row query lengths (``RaggedPagedKV``), KV read in place;
* a Qwen3.5 gated-delta-rule mixer runs its projections and the depthwise
  convolution on the packed tokens (each row's cached window ahead of its own
  tokens, rows one after another in one sequence) and the recurrence on the
  ``[B, q]`` layout for each row's width only.

``L_e = 0`` (``SplitExecutor(..., pack_from_first_layer=True)``, the
oracle-only mode) packs before the first decoder layer: no decoder layer sees
the whole block; only the embedding lookup and the rotary tables are computed
on ``[B, q]`` before the gather.

``SplitExecutor(..., graphs=True)`` runs the suffix from fixed addresses
instead (``StaticLayout``, ``SuffixRunner``): the packed token count is padded
up to a bucket, and the suffix layers of each device become one CUDA graph per
padded count, captured the first time that count is seen with the step's cache
and replayed afterwards. The host then issues a few copies and one graph
launch per device instead of every kernel of every suffix layer.

Nothing here is installed outside ``SplitExecutor.split``; the baseline
engine (``dflash.batch``) never imports this module.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
import itertools
import math
import sys
import time
import weakref

import torch
from torch.nn import functional as F

from . import batch_gdn, fastpath
from .cuda_graphs import FieldStore, Graph as _Graph, Segment as _Segment, capturing as _capturing, sync as _sync
from .model import _decoder_layers

FINISHED_ROW_POLICY = "computed_and_frozen"
EXECUTION_LAYOUT = "front_full_block__suffix_packed_ragged"
PACKED_LAYOUT = "all_layers_packed_ragged"
_FLASH_MAX_HEAD_DIM = 256
# Packed token counts of the graph path are padded to a multiple of this.
GRAPH_BUCKET = 8
STATIC_FAMILIES = ("qwen3", "qwen3_5", "qwen3_5_moe")


def exit_layer(num_layers, *, n=None, layer=None):
    """``L_e``: how many decoder layers run on the full block.

    ``n`` (an integer) gives ``floor(num_layers / n)`` by integer division
    (36 -> 12, 32 -> 10, 40 -> 13, 30 -> 10 at n = 3); ``layer`` gives it
    directly. Exactly one of them; the result must leave both parts nonempty,
    ``1 <= L_e < num_layers``.
    """
    if (n is None) == (layer is None):
        raise ValueError("give exactly one of a layer-cut N and an exit layer")
    if layer is None:
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"layer-cut N must be a positive integer, got {n!r}")
        layer = num_layers // n
    if isinstance(layer, bool) or not isinstance(layer, int):
        raise ValueError(f"exit layer must be an integer, got {layer!r}")
    if not 1 <= layer < num_layers:
        raise ValueError(f"exit layer L_e={layer} must satisfy 1 <= L_e < {num_layers}")
    return layer


def _stack_owner(target, layers):
    for module in target.modules():
        if module._modules.get("layers") is layers:
            return module
    raise ValueError("decoder stack has no owning module")


def describe_family(target, config):
    """Which per-family adapter the suffix needs; refuse what is not handled."""
    layers = _decoder_layers(target, config.num_hidden_layers)
    kinds = {type(layer).__name__ for layer in layers}
    if kinds <= {"Qwen3DecoderLayer"}:
        return "qwen3"
    if kinds <= {"Qwen3_5DecoderLayer"}:
        return "qwen3_5"
    if kinds <= {"Qwen3_5MoeDecoderLayer"}:
        return "qwen3_5_moe"
    if kinds <= {"Gemma4TextDecoderLayer"}:
        if getattr(config, "hidden_size_per_layer_input", 0):
            raise NotImplementedError("Gemma-4 per-layer inputs are not packed by the split executor")
        if getattr(config, "num_kv_shared_layers", 0):
            raise NotImplementedError("Gemma-4 KV-shared layers are not supported by the split executor")
        return "gemma4"
    raise NotImplementedError(f"split verify has no adapter for decoder layers {sorted(kinds)}")


class Layout:
    """Where each retained token of a step sits.

    ``widths[r]`` tokens of row ``r`` (``1 <= width <= q``) are packed in row
    order. Write positions are the row's stored length plus the offset in the
    block, for full-attention and for sliding-window storage separately.
    ``physical`` is the token count the suffix layers process: ``tokens``
    here, more with padding (``StaticLayout``).
    """
    static = False

    def __init__(self, widths, width, write_lengths, sliding_lengths=None):
        self.widths = [int(w) for w in widths]
        if any(not 1 <= w <= width for w in self.widths):
            raise ValueError(f"row widths must be in [1, {width}]: {self.widths}")
        self.width = width
        self.batch = len(self.widths)
        self.offsets = [0, *itertools.accumulate(self.widths)]
        self.tokens = self.physical = self.max_physical = self.offsets[-1]
        self.max_width = max(self.widths)
        self.write_lengths = list(write_lengths)
        self.sliding_lengths = list(sliding_lengths) if sliding_lengths is not None else None
        rows = [r for r, w in enumerate(self.widths) for _ in range(w)]
        local = [j for w in self.widths for j in range(w)]
        sliding = self.sliding_lengths or [0] * self.batch
        fields = dict(
            flat=[r * width + j for r, j in zip(rows, local)],
            pad=[r * self.max_width + j for r, j in zip(rows, local)],
            rows=rows,
            pos_full=[self.write_lengths[r] + j for r, j in zip(rows, local)],
            pos_sliding=[sliding[r] + j for r, j in zip(rows, local)],
            cu=self.offsets,
            widths=self.widths,
        )
        # One host tensor, one copy per device; the fields are slices of it.
        self._slices, start = {}, 0
        for name, values in fields.items():
            self._slices[name] = (start, start + len(values))
            start += len(values)
        self._host = torch.tensor(list(itertools.chain.from_iterable(fields.values())), dtype=torch.long)
        self._device = {}
        # Attention metadata of this step, shared by the layers of a device.
        self.meta = {}

    def conv_positions(self, device, span):
        """Where the packed GDN convolution input puts each row's ``span``
        cached window positions followed by its ``widths[r]`` tokens, rows one
        after another (``tokens + batch * span`` positions): token positions
        [T], window positions [B * span] and each row's first position [B]."""
        key = ("conv", str(device), span)
        if key not in self.meta:
            fields = self.on(device)
            starts = fields.cu[:-1].long() + span * torch.arange(self.batch, device=device)
            self.meta[key] = (torch.arange(self.tokens, device=device) + span * (fields.rows + 1),
                              (starts[:, None] + torch.arange(span, device=device)).reshape(-1), starts)
        return self.meta[key]

    def on(self, device):
        key = str(device)
        if key not in self._device:
            data = self._host.to(device)
            fields = {name: data[a:b] for name, (a, b) in self._slices.items()}
            fields["cu"] = fields["cu"].to(torch.int32)
            fields["widths"] = fields["widths"].to(torch.int32)
            self._device[key] = _Fields(**fields, gather=fields["flat"])
        return self._device[key]

    def compact(self, hidden):
        """[B, q, ...] -> [1, T, ...]: the retained tokens, row after row."""
        b, q = hidden.shape[:2]
        if (b, q) != (self.batch, self.width):
            raise ValueError(f"expected a [{self.batch}, {self.width}] block, got {tuple(hidden.shape)}")
        flat = hidden.reshape(b * q, *hidden.shape[2:])
        return flat.index_select(0, self.on(hidden.device).flat[:self.tokens])[None]

    def expand(self, packed, *, fill=0.0, out=None):
        """[1, n, ...] -> [B, q, ...], ``fill`` past each row's width.

        ``n`` is ``tokens`` or ``physical``; padding tokens land in one extra
        row that is dropped. ``out``: storage of at least ``B * q + 1`` rows to
        use instead of a new tensor. A static layout always has the extra row:
        a graph keeps the shapes of its capture, and a later step with the same
        ``physical`` may pad where the captured one did not.
        """
        n, rest = packed.shape[1], packed.shape[2:]
        rows = self.batch * self.width
        size = rows + (self.static or n > self.tokens)
        if out is None:
            out = packed.new_full((size, *rest), fill)
        else:
            out = out[:size]
            out.fill_(fill)
        out.index_copy_(0, self.on(packed.device).flat[:n], packed[0])
        return out[:rows].view(self.batch, self.width, *rest)


@dataclass
class _Fields:
    flat: torch.Tensor
    pad: torch.Tensor
    rows: torch.Tensor
    pos_full: torch.Tensor
    pos_sliding: torch.Tensor
    cu: torch.Tensor
    widths: torch.Tensor
    # Slot of each packed token in a [B * q] output; ``flat`` without padding.
    gather: torch.Tensor
    # StaticLayout only.
    route: torch.Tensor = None
    token_at: torch.Tensor = None
    window_at: torch.Tensor = None
    starts: torch.Tensor = None
    used: torch.Tensor = None
    cu_k: torch.Tensor = None
    pages: torch.Tensor = None


class StaticLayout(Layout):
    """A ``Layout`` padded to ``physical`` tokens, its device fields in fixed
    storage (``FieldStore``), so that a graph captured on one step reads every
    later step's values where it read them.

    Padding tokens follow the last row and never reach a row's result. In
    attention they extend the last row's causal query sequence, their K/V
    written right after that row's tokens: the row's own queries see the same
    keys (causal alignment is to the end), and the slots are rewritten before
    any later read. A sequence of their own would cost the flash kernel a
    grid row (+7% at head dim 128 for 16 rows; and one without keys has its
    LSE written out of bounds by torch's split-KV kernel). The GDN conv puts
    them after the last row's tokens and the ``[B, q]`` scatter into one
    extra row (both dropped), reads of ``[B, q]`` outputs take slot 0, and
    their routed experts are token 0's. ``max_pads`` bounds the padding of
    every layout with this ``physical``, so ``max_query``, which a graph
    keeps, holds for all of them. Full attention and GDN layers only: sliding
    or wide-head layers are refused by the executor.
    """
    static = True

    def __init__(self, widths, width, write_lengths, *, physical, max_physical, max_pads, page, span, stores):
        super().__init__(widths, width, write_lengths)
        if not self.tokens <= physical <= max_physical:
            raise ValueError(f"physical {physical} outside [{self.tokens}, {max_physical}]")
        pads = physical - self.tokens
        if pads > max_pads:
            raise ValueError(f"{pads} padding tokens, at most {max_pads} for physical {physical}")
        end = self.write_lengths[-1] + self.widths[-1] + pads
        if end > page:
            raise RuntimeError(f"no room for {pads} padding K/V after the last row: {end} of {page}")
        self.physical, self.max_physical = physical, max_physical
        self.max_query = max(width, min(width + max_pads, physical - self.batch + 1))
        self.stores = stores
        self.span = span
        self._values = self.values(self.widths, width, self.write_lengths, physical, page, span)

    @staticmethod
    def values(widths, width, write_lengths, physical, page, span):
        """The fields as (name, dtype, entries), in storage order."""
        b, tokens = len(widths), sum(widths)
        pads = physical - tokens
        offsets = [0, *itertools.accumulate(widths)]
        rows = [r for r, w in enumerate(widths) for _ in range(w)]
        local = [j for w in widths for j in range(w)]
        flat = [r * width + j for r, j in zip(rows, local)]
        used = [n + w for n, w in zip(write_lengths, widths)]
        fields = [
            ("flat", torch.long, flat + [b * width] * pads),
            ("gather", torch.long, flat + [0] * pads),
            ("rows", torch.long, rows + [b - 1] * pads),
            ("pos_full", torch.long, [write_lengths[r] + j for r, j in zip(rows, local)]
             + [used[-1] + j for j in range(pads)]),
            ("route", torch.long, list(range(tokens)) + [0] * pads),
            ("cu", torch.int32, offsets[:-1] + [physical]),
            ("widths", torch.int32, list(widths)),
            ("used", torch.int32, used[:-1] + [used[-1] + pads]),
            ("cu_k", torch.int32, [r * page for r in range(b + 1)]),
            ("pages", torch.int32, list(range(b))),
        ]
        if span:
            fields += [
                ("token_at", torch.long, [i + span * (r + 1) for i, r in enumerate(rows)]
                 + [tokens + b * span + j for j in range(pads)]),
                ("window_at", torch.long, [o + span * r + s for r, o in enumerate(offsets[:-1]) for s in range(span)]),
                ("starts", torch.long, [o + span * r for r, o in enumerate(offsets[:-1])]),
            ]
        return fields

    @staticmethod
    def sizes(fields):
        return tuple(sum(len(v) for _, d, v in fields if d == dtype) for dtype in (torch.long, torch.int32))

    def on(self, device):
        key = str(device)
        if key not in self._device:
            dtypes = (torch.long, torch.int32)
            groups = [[(name, values) for name, d, values in self._values if d == dtype] for dtype in dtypes]
            if not hasattr(self, "_host_values"):  # one host copy, written to every device's store
                self._host_values = [torch.tensor(list(itertools.chain.from_iterable(v for _, v in group)), dtype=dtype)
                                     for group, dtype in zip(groups, dtypes)]
            data = self.stores(device, self.sizes(self._values)).load(self._host_values)
            fields = {}
            for group, tensor in zip(groups, data):
                start = 0
                for name, values in group:
                    fields[name] = tensor[start:start + len(values)]
                    start += len(values)
            fields["pages"] = fields["pages"][:, None]
            empty = fields["flat"][:0]
            self._device[key] = _Fields(**fields, pad=empty, pos_sliding=empty)
        return self._device[key]

    def conv_positions(self, device, span):
        if span != self.span:
            raise ValueError(f"conv span {span}, the layout was built for {self.span}")
        fields = self.on(device)
        return fields.token_at, fields.window_at, fields.starts


@dataclass
class RaggedPagedKV:
    """``PagedKV`` with per-row query lengths: the packed query of a split suffix."""
    buffers: list
    used: list
    layout: Layout
    role: str

    def attend(self, query, *, causal, window=None, scale=None):
        keys, values = self.buffers
        if query.shape[0] != 1 or query.shape[2] != self.layout.physical:
            raise ValueError(f"packed query must be [1, heads, {self.layout.physical}, dim], got {tuple(query.shape)}")
        if not query.is_cuda:
            return self._attend_reference(query, causal=causal, window=window, scale=scale)
        if query.shape[-1] > _FLASH_MAX_HEAD_DIM:
            return self._attend_wide(query, causal=causal, window=window, scale=scale)
        if query.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("ragged flash requires fp16/bf16")
        _, heads, tokens, dim = query.shape
        layout = self.layout
        device = query.device
        if layout.static:
            # Fixed fields and bounds: the padding ends the last row's sequence. The maximum
            # lengths only bound the grid; each sequence reads its own length.
            fields = layout.on(device)
            cu_q, cu_k, used, pages = fields.cu, fields.cu_k, fields.used, fields.pages
            max_q, max_k = layout.max_query, keys.shape[2]
        else:
            meta = layout.meta
            key = ("flash", str(device), keys.shape[2], tuple(self.used))
            if key not in meta:
                meta[key] = (
                    torch.arange(layout.batch + 1, device=device, dtype=torch.int32) * keys.shape[2],
                    torch.tensor(self.used, device=device, dtype=torch.int32),
                    torch.arange(layout.batch, device=device, dtype=torch.int32)[:, None],
                )
            cu_k, used, pages = meta[key]
            cu_q, max_q, max_k = layout.on(device).cu, layout.max_width, max(self.used)
        q = query.transpose(1, 2).reshape(tokens, heads, dim)
        left = -1 if window is None else window - 1
        right = 0 if causal else left
        result = torch.ops.aten._flash_attention_forward(
            q, keys.transpose(1, 2), values.transpose(1, 2),
            cu_q, cu_k, max_q, max_k, 0.0, causal, False,
            scale=scale, window_size_left=left, window_size_right=right,
            # Same single split as the full-width path (batch_attention.PagedKV).
            seqused_k=used, block_table=pages, num_splits=1,
        )[0]
        fastpath._count(f"attention:flash_ragged_{self.role}")
        return result.reshape(1, tokens, heads, dim)

    def _mask(self, device, width, causal, window):
        """[B, width, end] visibility; query j of row r sits at used_r - w_r + j."""
        used = torch.tensor(self.used, device=device)[:, None, None]
        widths = torch.tensor(self.layout.widths, device=device)[:, None, None]
        end = max(self.used)
        kpos = torch.arange(end, device=device)[None, None, :]
        qpos = used - widths + torch.arange(width, device=device)[None, :, None]
        mask = kpos < used
        if causal:
            mask = mask & (kpos <= qpos)
        if window is not None:
            mask = mask & (qpos - kpos < window)
            if not causal:
                mask = mask & (kpos - qpos < window)
        return mask

    def _attend_wide(self, query, *, causal, window, scale):
        """Heads wider than the flash kernel (Gemma-4 full attention): the
        folded-GQA masked SDPA of ``PagedKV._attend_wide`` on the rows padded
        to the widest one. Padding queries attend to valid keys and are dropped."""
        keys, values = self.buffers
        layout = self.layout
        _, heads, tokens, dim = query.shape
        kv = keys.shape[1]
        groups = heads // kv
        width = layout.max_width
        fields = layout.on(query.device)
        padded = query.new_zeros((layout.batch * width, heads, dim))
        padded.index_copy_(0, fields.pad, query[0].transpose(0, 1))
        padded = padded.view(layout.batch, width, heads, dim).transpose(1, 2)
        end = max(self.used)
        meta = layout.meta
        key = ("wide", str(query.device), groups, causal, window, tuple(self.used))
        if key not in meta:
            mask = self._mask(query.device, width, causal, window)
            meta[key] = None if bool(mask.all()) else mask.repeat(1, groups, 1)[:, None]
        folded = padded.reshape(layout.batch, kv, groups * width, dim)
        out = F.scaled_dot_product_attention(folded, keys[:, :, :end], values[:, :, :end],
                                             attn_mask=meta[key], scale=scale)
        out = out.reshape(layout.batch, heads, width, dim).transpose(1, 2).reshape(layout.batch * width, heads, dim)
        fastpath._count(f"attention:masked_ragged_{self.role}")
        return out.index_select(0, fields.pad)[None]

    def _attend_reference(self, query, *, causal, window, scale):
        """CPU: one masked SDPA per row (padding queries: 0, as the flash path's)."""
        keys, values = self.buffers
        layout = self.layout
        out = query.new_zeros((1, layout.physical, query.shape[1], query.shape[-1]))
        for row, (start, stop) in enumerate(zip(layout.offsets, layout.offsets[1:])):
            used, width = self.used[row], stop - start
            qpos = used - width + torch.arange(width)
            distance = qpos[:, None] - torch.arange(used)[None, :]
            mask = torch.ones_like(distance, dtype=torch.bool)
            if causal:
                mask &= distance >= 0
            if window is not None:
                mask &= distance < window
                if not causal:
                    mask &= distance > -window
            result = F.scaled_dot_product_attention(
                query[:, :, start:stop], keys[row:row + 1, :, :used], values[row:row + 1, :, :used],
                attn_mask=mask[None, None], scale=scale, enable_gqa=True)
            out[0, start:stop] = result[0].transpose(0, 1)
        fastpath._count(f"attention:reference_ragged_{self.role}")
        return out


class PackedCacheView:
    """What suffix layers get as ``past_key_values``: the step's ``TargetCache``
    storage, written at each packed token's own row and position.

    Deliberately has no ``to`` method: accelerate's device hooks pass objects
    without one through untouched.
    """

    def __init__(self, cache, layout):
        self.cache = cache
        self.layout = layout

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        cache, layout = self.cache, self.layout
        sliding = cache._window(layer_idx) is not None
        if layer_idx not in cache.buffers:
            raise RuntimeError(f"layer {layer_idx} has no preallocated KV; the prefill import must run first")
        buffers = cache.buffers[layer_idx]
        fields = layout.on(key_states.device)
        positions = fields.pos_sliding if sliding else fields.pos_full
        for dest, src in zip(buffers, (key_states, value_states)):
            dest[fields.rows, :, positions] = src[0].transpose(0, 1)
        written = cache.sliding_lengths if sliding else cache.write_lengths
        used = [n + w for n, w in zip(written, layout.widths)]
        # The views only carry the paged KV to the attention call; a static layout's keep fixed shapes.
        key, value = buffers if layout.static else (t[:, :, :max(used)] for t in buffers)
        key = key[:]
        key._dflash_paged_kv = RaggedPagedKV(buffers, used, layout, "target")
        return key, value


class SplitGDNTransaction(batch_gdn.GDNPrefixTransaction):
    """``GDNPrefixTransaction`` (prefix mode, deferred) with explicit layer IDs.

    Front layers reach ``recur`` through batch_gdn's dispatchers; their layer is
    the cache layer that owns the state tensor. Suffix layers record
    themselves through ``suffix``. ``commit`` checks every GDN layer appears
    exactly once before it advances anything.
    """

    def __init__(self, cache):
        super().__init__(cache, mode="prefix", deferred=True)
        self.cache = cache
        self.layer_of = {}
        for index, layer in enumerate(cache.layers):
            if hasattr(layer, "recurrent_states"):
                state = layer.recurrent_states[0]
                if state is not None:
                    self.layer_of[state.data_ptr()] = index
        self.expected = sorted(self.layer_of.values())

    def recur(self, q, k, v, g, beta, state):
        fastpath._count("gdn:batch_recurrent")
        layer = self.layer_of[state.data_ptr()]
        out = batch_gdn.recurrence(q, k, v, g, beta, state)
        self.entries.append((layer, self.cache.layers[layer], [q, k, v, g, beta, self._conv], []))
        self._conv = None
        return out, state

    def suffix(self, layer, q, k, v, g, beta, lengths, starts):
        """A suffix layer's verify: outputs up to each row's width, state untouched.
        Its conv input is packed: row ``r``'s window starts at ``starts[r]``."""
        fastpath._count("gdn:packed_suffix_recurrent")
        state = self.cache.layers[layer].recurrent_states[0]
        out = batch_gdn.recurrence(q, k, v, g, beta, state, lengths=lengths)
        self.entries.append((layer, self.cache.layers[layer], [q, k, v, g, beta, (self._conv, starts)], []))
        self._conv = None
        return out

    def commit(self, kept):
        layers = [entry[0] for entry in self.entries]
        if sorted(layers) != self.expected:
            raise RuntimeError(f"GDN transaction saw layers {layers}, expected each of {self.expected} once")
        self._on.clear()
        for _, layer, (q, k, v, g, beta, conv), _ in self.entries:
            state = layer.recurrent_states[0]
            lengths = self._lengths(state.device, kept)
            batch_gdn.recurrence(q, k, v, g, beta, state, lengths=lengths, output=False, final=state)
            window = layer.conv_states[0]
            index = lengths.long()[:, None] + torch.arange(window.shape[-1], device=window.device)
            if isinstance(conv, tuple):
                # Packed [1, C, T + B * span]: the row's window and tokens from starts[r].
                packed, starts = conv
                window.copy_(packed[0][:, starts[:, None] + index].transpose(0, 1))
            else:
                window.copy_(conv.gather(2, index[:, None].expand(-1, conv.shape[1], -1)))
        self.entries.clear()


def packed_conv(layout, mixed_qkv, window, conv, *args, out=None, **kwargs):
    """``conv`` (a causal_conv1d_fn) of packed ``[1, n, C]`` inputs after each
    row's cached ``window`` ``[B, C, span]``: LinearAttentionLayer.update_conv_state's
    concatenation, per row, with the rows one after another in one sequence
    (``n = physical``: padding tokens after the last row).

    Returns the outputs at the ``n`` tokens ``[1, n, C]`` and each row's first
    position in the conv input, which the transaction records for its commit.
    ``out``: storage for the conv input (``C * (n + B * span)`` elements at least).
    """
    span, channels = window.shape[-1], mixed_qkv.shape[-1]
    token_at, window_at, starts = layout.conv_positions(mixed_qkv.device, span)
    size = mixed_qkv.shape[1] + layout.batch * span
    full = mixed_qkv.new_empty((channels, size)) if out is None else out[:channels * size].view(channels, size)
    full.index_copy_(1, token_at, mixed_qkv[0].t())
    full.index_copy_(1, window_at, window.permute(1, 0, 2).reshape(channels, -1))
    result = conv(full[None], *args, **kwargs)
    return result[0].index_select(1, token_at).t()[None], starts


def packed_gdn_forward(mixer, state, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    """Qwen3.5 ``GatedDeltaNet.forward`` for a packed ``[1, T, H]`` suffix input.

    Same operations as the transformers forward of a cached multi-token call;
    only the token layout differs: projections, gates, the convolution and the
    output norm run on the ``T`` packed tokens, the recurrence on ``[B, q]``
    with each row's width.

    The convolution input holds each row's cached window followed by its
    tokens, rows one after another, as one sequence. A ``span + 1``-tap filter
    never reaches back past a row's own window, so every kept output is the
    one the per-row ``[B, span + q]`` call computes, by the same kernel and
    arithmetic, on ``T + B * span`` positions instead of ``B * (span + q)``.
    The outputs at window positions (which see the previous row) are dropped.

    What the commit reads (the conv input, the recurrence inputs) is written
    to ``state.storage``: fixed buffers on the graph path.
    """
    if attention_mask is not None:
        raise ValueError("packed GDN takes no padding mask")
    layout, view = state.layout, state.view
    module = sys.modules[type(mixer).__module__]
    batch, width, index = layout.batch, layout.width, mixer.layer_idx
    tokens = hidden_states.shape[1]
    device = hidden_states.device
    cache_layer = view.cache.layers[index]
    if not cache_layer.has_previous_state[0]:
        raise RuntimeError("packed GDN runs after the prefill only")
    fields = layout.on(device)

    mixed_qkv = mixer.in_proj_qkv(hidden_states)
    z = mixer.in_proj_z(hidden_states)
    b = mixer.in_proj_b(hidden_states)
    a = mixer.in_proj_a(hidden_states)

    # The write of the last window into the cache (update_conv_state) is
    # skipped: commit() takes it from the conv input.
    window = cache_layer.conv_states[0]
    conv_input = state.storage(("conv", index), (window.shape[1] * (layout.max_physical + batch * window.shape[-1]),),
                               mixed_qkv.dtype, device)
    mixed, starts = packed_conv(layout, mixed_qkv, window, module.causal_conv1d_fn,
                                mixer.conv1d.weight.squeeze(1), mixer.conv1d.bias, out=conv_input,
                                activation=mixer.activation, **kwargs)
    mixed = layout.expand(mixed)
    query, key, value = torch.split(mixed, [mixer.key_dim, mixer.key_dim, mixer.value_dim], dim=-1)
    # Contiguous copies with the k heads repeated (repeat_interleave's values),
    # the recurrence's own layout: it copies nothing more.
    heads, repeat = mixer.num_v_heads, mixer.num_v_heads // mixer.num_k_heads
    inputs = []
    for name, part, dim in (("q", query, mixer.head_k_dim), ("k", key, mixer.head_k_dim), ("v", value, mixer.head_v_dim)):
        rows = 1 if name == "v" else repeat
        dest = state.storage((name, index), (batch, width, heads, dim), mixed.dtype, device)
        dest.view(batch, width, heads // rows, rows, dim).copy_(
            part.reshape(batch, width, heads // rows, 1, dim).expand(-1, -1, -1, rows, -1))
        inputs.append(dest)
    query, key, value = inputs
    slots = batch * width + 1
    beta = layout.expand(b.sigmoid(), out=state.storage(("beta", index), (slots, heads), b.dtype, device))
    g = layout.expand(-mixer.A_log.float().exp() * F.softplus(a.float() + mixer.dt_bias),
                      out=state.storage(("g", index), (slots, heads), torch.float32, device))

    core = state.transaction.suffix(index, query, key, value, g, beta, fields.widths, starts)
    core = core.reshape(batch * width, *core.shape[2:]).index_select(0, fields.gather)
    core = core.reshape(-1, mixer.head_v_dim)
    z = z.reshape(-1, mixer.head_v_dim)
    core = mixer.norm(core, z).reshape(1, tokens, -1)
    return mixer.out_proj(core)


class _StepState:
    def __init__(self, executor, layout, cache, transaction, timer, outputs=(), decide=None):
        # ``layout`` None: ``decide(hidden)`` gives it at the first suffix layer, from the front's output
        # (the early-cut modes: the widths come from a detector on h_{L_e}, so they exist only mid-forward).
        self.cache = cache
        self.decide = decide
        self.layout = self.view = None
        self.transaction = transaction
        self.timer = timer
        self.packed = {}
        self.runner = executor.runner if (layout.static if layout is not None else executor.runner is not None) else None
        if layout is not None:
            self.set_layout(layout)
        # Graph path: the suffix layers whose outputs the forward returns (taps and
        # the last), their results, and each layer's own forward behind the stub.
        self.wanted = tuple(sorted(set(outputs) | {executor.num_layers - 1}))
        self.results = {}
        self.forwards = {}

    def set_layout(self, layout):
        if layout.static != (self.runner is not None):
            raise ValueError("the step's layout must match the executor's path (static on the graph path)")
        self.layout = layout
        self.view = PackedCacheView(self.cache, layout)

    def resolve(self, hidden):
        """The deferred layout from the front's output ``hidden`` ([B, q, H]); a no-op once set."""
        if self.layout is None:
            if self.decide is None:
                raise RuntimeError("a split step without a layout needs decide()")
            self.set_layout(self.decide(hidden))

    def storage(self, key, shape, dtype, device):
        """A tensor the GDN commit reads after the forward: fixed on the graph path."""
        if self.runner is None:
            return torch.empty(shape, dtype=dtype, device=device)
        return self.runner.storage(key, shape, dtype, device)

    def pack(self, value):
        """Gather a ``[B, q, ...]`` tensor (or a tuple of them) once per step."""
        if value is None:
            return None
        if isinstance(value, tuple):
            return tuple(self.pack(v) for v in value)
        key = id(value)
        if key not in self.packed:
            self.packed[key] = (value, self.layout.compact(value))
        return self.packed[key][1]


class StepTimer:
    """Phase durations of one step, synchronizing every device at each mark.

    Only for prefix diagnostics: the synchronization changes what it times.
    """

    def __init__(self, devices):
        self.devices = list(devices)
        self.times = {}
        self._last = None

    def _sync(self):
        for device in self.devices:
            torch.cuda.synchronize(device)

    def start(self):
        self._sync()
        self._last = time.perf_counter()

    def mark(self, name):
        self._sync()
        now = time.perf_counter()
        self.times[name] = self.times.get(name, 0.0) + now - self._last
        self._last = now


def _router(layer):
    """The top-k router of a Qwen3.5-MoE decoder layer (outputs logits, scores, indices)."""
    gate = getattr(getattr(layer, "mlp", None), "gate", None)
    if gate is None or not type(gate).__name__.endswith("TopKRouter"):
        raise NotImplementedError(f"no top-k router found in {type(layer).__name__}")
    return gate


def _route_padding(state, module, args, output):
    """Router hook of the static path: padding tokens take token 0's experts, so
    they read no expert weights the step does not read anyway."""
    logits, scores, indices = output
    return logits, scores, indices.index_select(0, state.layout.on(indices.device).route)


def _static_stub(index, state, hidden, *args, **kwargs):
    """A suffix layer under the static path: its result (the runner computed it) or its input."""
    return state.results.get(index, hidden)


class SuffixRunner:
    """The packed suffix of ``StaticLayout`` steps, eagerly or by CUDA graphs.

    ``physical(T)`` pads the packed token count up to a multiple of ``bucket``;
    on MoE models at least to the first count on the large expert path (32 at
    top-8 and threshold 256): the small path's ``torch.unique`` syncs the host,
    which no graph can.

    The suffix layers on one device form a segment; per segment and padded
    count there is one graph. The first step with a count (and this cache) runs
    the suffix eagerly on a side stream -- this step's values, so the KV it
    writes are the ones the replay rewrites; Triton and cuBLAS see the shapes
    once -- captures it and replays it; later steps only replay. That interval,
    between device syncs, goes to ``stats['capture_s']`` for the engine to
    exclude like the teacher. Graphs hold the cache's addresses: a new cache
    drops them. A count that cannot be captured (no CUDA, MoE off the fused
    kernel, a failed capture: ``failures``) runs the same padded suffix eagerly.
    """

    def __init__(self, executor, *, graphs=True, bucket=GRAPH_BUCKET):
        self.executor = executor
        self.graphs = graphs
        self.bucket = bucket
        self.segments = []
        for index in executor.suffix:
            device = next(executor.layers[index].parameters()).device
            if self.segments and self.segments[-1].device == device:
                self.segments[-1].layers.append(index)
            else:
                self.segments.append(_Segment(device, [index]))
        self.devices = list(dict.fromkeys(s.device for s in self.segments))
        # The cached conv window: transformers keeps conv_kernel_size positions.
        self.span = getattr(executor.config, "linear_conv_kernel_dim", 0) if executor.gdn else 0
        self.stores, self.inputs, self.buffers = {}, {}, {}
        self.captured, self.pools, self.streams = {}, {}, {}
        self.shape = None
        self._cache = None
        self.stats = dict(captures=0, capture_s=0.0, replays=0, eager=0)
        self.failures = {}

    def minimum(self):
        """The smallest padded count: one bucket, on MoE models the first one off the small expert path."""
        size = self.bucket
        if self.executor.moe and self.executor.top_k:
            while fastpath.moe_path(size, self.executor.top_k) == "small":
                size += self.bucket
        return size

    def physical(self, tokens):
        return max(self.minimum(), -(-tokens // self.bucket) * self.bucket)

    def max_pads(self, physical, batch):
        """The most padding of a ``physical`` count: below a bucket, or at the minimum down to a token a row."""
        return max(self.bucket - 1, physical - batch) if physical == self.minimum() else self.bucket - 1

    def room(self):
        """K/V slots the padding may take past the last row's tokens: what the cache adds."""
        return max(self.bucket, self.minimum())

    def describe(self):
        return dict(graphs=self.graphs, bucket=self.bucket, minimum=self.minimum(),
                    segments=[dict(device=str(s.device), layers=[s.layers[0], s.layers[-1]]) for s in self.segments],
                    padding=("packed T padded to a multiple of the bucket (MoE: at least the minimum, the first "
                             "count on the large expert path); padding tokens: the end of the last row's causal "
                             "attention sequence, KV right after its tokens (cache room added), outputs dropped, "
                             "GDN outputs dropped, token 0's experts"))

    def layout(self, widths, width, cache):
        batch = len(widths)
        if self.shape != (batch, width):
            self.release()
            self.stores.clear()
            self.inputs.clear()
            self.buffers.clear()
            self.shape = (batch, width)
        if self._cache is None or self._cache() is not cache:
            self.release()
            self._cache = weakref.ref(cache)
        physical = self.physical(sum(widths))
        return StaticLayout(widths, width, cache.write_lengths, physical=physical,
                            max_physical=self.physical(batch * width), max_pads=self.max_pads(physical, batch),
                            page=cache.capacity, span=self.span, stores=self.store)

    def store(self, device, sizes):
        """The device's FieldStore, sized once for the largest padded count."""
        key = str(device)
        if key not in self.stores:
            if _capturing():
                raise RuntimeError("field storage allocated during a capture")
            batch, width = self.shape
            most = StaticLayout.sizes(StaticLayout.values([width] * batch, width, [0] * batch,
                                                          self.physical(batch * width), 1, self.span))
            self.stores[key] = FieldStore(device, most)
        return self.stores[key]

    def storage(self, key, shape, dtype, device):
        """A fixed buffer per key (the GDN commit's inputs), allocated outside any capture."""
        numel = math.prod(shape)
        buffer = self.buffers.get(key)
        if buffer is None or buffer.dtype != dtype or buffer.device != torch.device(device) or buffer.numel() < numel:
            if _capturing():
                raise RuntimeError(f"buffer {key} allocated during a capture")
            buffer = self.buffers[key] = torch.zeros(numel, dtype=dtype, device=device)
        return buffer[:numel].view(shape)

    def _input(self, device, name, like):
        key = (str(device), name)
        if key not in self.inputs:
            self.inputs[key] = like.new_zeros((1, self.physical(math.prod(self.shape)), like.shape[-1]), device=device)
        return self.inputs[key]

    def capturable(self, physical):
        if not self.graphs or any(d.type != "cuda" for d in self.devices):
            return False
        moe, top_k = self.executor.moe, self.executor.top_k
        return not (moe and top_k) or fastpath.moe_path(physical, top_k) == "fused"

    def run(self, state, hidden, kwargs):
        """The suffix of one forward from its first layer's input ``hidden``
        ([B, q, H]); returns {layer: [1, T, H]} for the wanted layers and the
        last layer of each segment."""
        layout = state.layout
        physical, tokens = layout.physical, layout.tokens
        packed = layout.compact(hidden)
        cos, sin = state.pack(kwargs.pop("position_embeddings"))
        if state.timer:
            state.timer.mark("compact")
        for device in self.devices:
            layout.on(device)
        self._input(self.devices[0], "hidden", packed)[:, :tokens].copy_(packed)
        for device in self.devices:
            self._input(device, "hidden", packed)  # a later segment's input: the previous one's output, all physical rows
            self._input(device, "cos", cos)[:, :tokens].copy_(cos)
            self._input(device, "sin", sin)[:, :tokens].copy_(sin)
        key = (physical, state.wanted)
        if key not in self.captured and self.capturable(physical):
            self._capture(key, state, kwargs)
        graphs = self.captured.get(key)
        results = self._replay(graphs, state, physical) if graphs else self._eager(state, physical, kwargs)
        return {layer: out[:, :tokens] for layer, out in results.items()}

    def _segment(self, segment, state, physical, kwargs):
        key = str(segment.device)
        hidden = self.inputs[(key, "hidden")][:, :physical]
        embeddings = (self.inputs[(key, "cos")][:, :physical], self.inputs[(key, "sin")][:, :physical])
        outputs = {}
        for index in segment.layers:
            hidden = state.forwards[index](hidden, position_embeddings=embeddings, **kwargs)
            if isinstance(hidden, tuple):
                hidden = hidden[0]
            if index in state.wanted or index == segment.layers[-1]:
                outputs[index] = hidden
        return outputs

    def _next(self, segment, physical, previous):
        if previous is not None:
            self.inputs[(str(segment.device), "hidden")][:, :physical].copy_(previous)

    def _eager(self, state, physical, kwargs):
        results, previous = {}, None
        for segment in self.segments:
            self._next(segment, physical, previous)
            outputs = self._segment(segment, state, physical, kwargs)
            previous = outputs[segment.layers[-1]]
            results.update(outputs)
        self.stats["eager"] += 1
        return results

    def _replay(self, graphs, state, physical):
        results, previous = {}, None
        for segment, captured in zip(self.segments, graphs):
            self._next(segment, physical, previous)
            with torch.cuda.device(segment.device):
                captured.graph.replay()
            if captured.entries:  # GDN layers only; a full-attention stack has no transaction
                state.transaction.entries.extend(captured.entries)
            for name, count in captured.counts.items():
                fastpath.counters[name] = fastpath.counters.get(name, 0) + count
            previous = captured.outputs[segment.layers[-1]]
            results.update(captured.outputs)
        self.stats["replays"] += 1
        return results

    def _capture(self, key, state, kwargs):
        physical = key[0]
        _sync(self.devices)
        started = time.perf_counter()
        if not self.pools:
            # The first capture since a release: return the prefill's reserved transients first, as
            # rect_graphs.RectRunner._capture (a capture's private pool cannot use them).
            torch.cuda.empty_cache()
        # Warmup and capture record their GDN entries and counters apart from the step's.
        recorder = SplitGDNTransaction(state.view.cache)
        saved = state.transaction, batch_gdn._active, dict(fastpath.counters)
        state.transaction = batch_gdn._active = recorder
        graphs, previous = [], None
        try:
            for segment in self.segments:
                device = segment.device
                self._next(segment, physical, previous)
                if str(device) not in self.pools:
                    with torch.cuda.device(device):
                        self.streams.setdefault(str(device), torch.cuda.Stream())
                        self.pools[str(device)] = torch.cuda.graph_pool_handle()
                stream = self.streams[str(device)]
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.device(device), torch.cuda.stream(stream):
                    previous = self._segment(segment, state, physical, kwargs)[segment.layers[-1]]
                    recorder.entries.clear()
                    before = dict(fastpath.counters)
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin(pool=self.pools[str(device)])
                    try:
                        outputs = self._segment(segment, state, physical, kwargs)
                    finally:
                        graph.capture_end()
                torch.cuda.current_stream(device).wait_stream(stream)
                counts = {name: n - before.get(name, 0) for name, n in fastpath.counters.items()
                          if n != before.get(name, 0)}
                graphs.append(_Graph(graph, outputs, list(recorder.entries), counts))
                recorder.entries.clear()
        except Exception as error:  # noqa: BLE001 -- recorded; this count runs eagerly from now on
            self.failures[physical] = f"{type(error).__name__}: {error}"
            graphs = None
        finally:
            state.transaction, batch_gdn._active = saved[0], saved[1]
            fastpath.counters.clear()
            fastpath.counters.update(saved[2])
            _sync(self.devices)
        self.captured[key] = graphs
        self.stats["captures"] += 1
        self.stats["capture_s"] += time.perf_counter() - started

    def release(self):
        """Drop the graphs (they hold the cache's addresses) and their pools."""
        self.captured.clear()
        self.pools.clear()
        self._cache = None


class SplitExecutor:
    """Per-engine split description; ``split()`` scopes one verify forward."""

    def __init__(self, target, config, exit_layer, *, pack_from_first_layer=False, graphs=False):
        self.config = config
        self.family = describe_family(target, config)
        self.layers = _decoder_layers(target, config.num_hidden_layers)
        self.norm = _stack_owner(target, self.layers).norm
        self.num_layers = len(self.layers)
        # L_e = 0 only when asked for by name (oracle-only); a layer cut keeps both parts nonempty.
        if pack_from_first_layer:
            if exit_layer != 0:
                raise ValueError(f"packing from the first layer means L_e = 0, got {exit_layer}")
        elif not 1 <= exit_layer < self.num_layers:
            raise ValueError(f"exit layer L_e={exit_layer} must satisfy 1 <= L_e < {self.num_layers}")
        self.exit_layer = exit_layer
        self.pack_from_first_layer = pack_from_first_layer
        types = list(getattr(config, "layer_types", None) or ["full_attention"] * self.num_layers)
        self.layer_types = types
        self.suffix = list(range(exit_layer, self.num_layers))
        self.gdn = [i for i, t in enumerate(types) if t == "linear_attention"]
        self.attention = [i for i, t in enumerate(types) if t != "linear_attention"]
        self.wide = [i for i in self.attention if self._head_dim(i) > _FLASH_MAX_HEAD_DIM]
        self.moe = [i for i, layer in enumerate(self.layers)
                    if any(hasattr(m, "gate_up_proj") and hasattr(m, "has_gate") for m in layer.modules())]
        self.top_k = (getattr(config, "num_experts_per_tok", None) or getattr(config, "top_k_experts", None))
        # graphs: the suffix on the static path (StaticLayout, SuffixRunner), by CUDA graphs where it can.
        self.runner = None
        if graphs:
            if self.family not in STATIC_FAMILIES or self.wide or "sliding_attention" in types:
                raise NotImplementedError(f"the graph path covers {STATIC_FAMILIES} without sliding or wide-head "
                                          f"layers, not {self.family}")
            for index in self.moe:
                _router(self.layers[index])
            self.runner = SuffixRunner(self)

    def _head_dim(self, index):
        attention = getattr(self.layers[index], "self_attn", None)
        return getattr(attention, "head_dim", 0) if attention is not None else 0

    def counts(self):
        """Layers per part, for the sweep's kernel coverage check."""
        front = set(range(self.exit_layer))
        part = lambda layers: dict(front=sum(i in front for i in layers),  # noqa: E731
                                   suffix=sum(i not in front for i in layers))
        return dict(num_layers=self.num_layers, exit_layer=self.exit_layer,
                    gdn=part(self.gdn), attention=part(self.attention), wide_attention=part(self.wide),
                    moe=part(self.moe))

    def layout(self, widths, width, cache):
        """The step's Layout of the retained ``widths``: static on the graph path."""
        if self.runner is not None:
            return self.runner.layout(widths, width, cache)
        return Layout(widths, width, cache.write_lengths, cache.sliding_lengths if cache.sliding_capacity else None)

    def release(self):
        """Drop what holds a finished run's cache (the graphs)."""
        if self.runner is not None:
            self.runner.release()

    def describe(self):
        policy = fastpath.moe_dispatch_policy()
        return dict(family=self.family,
                    execution_layout=PACKED_LAYOUT if self.pack_from_first_layer else EXECUTION_LAYOUT,
                    finished_row_policy=FINISHED_ROW_POLICY,
                    suffix_execution=(dict(path="static", **self.runner.describe()) if self.runner is not None
                                      else dict(path="eager")),
                    **self.counts(), moe_top_k=self.top_k,
                    dense_kept=dict(
                        gdn="q/k/v split and repeat on [B, q] with zeros past each row's width (the "
                            "depthwise conv runs on the packed tokens)",
                        wide_attention="folded SDPA on rows padded to the step's widest row",
                        moe_dispatch=f"per expert call of T tokens: small in-place expert GEMM when "
                                     f"{policy['small_path']}, {policy['large_kernel']} when {policy['large_path']}; "
                                     f"front and suffix calls decide on their own T"))

    def moe_path(self, tokens):
        """The expert path of one MoE call with ``tokens`` inputs (None: no MoE layers)."""
        if self.top_k is None or not self.moe:
            return None
        return fastpath.moe_path(tokens, self.top_k)

    def moe_padding(self, tokens):
        """Token columns the small path's kernel pads to (a power of two, at least 16)."""
        return max(16, 1 << (tokens - 1).bit_length()) - tokens if self.moe_path(tokens) == "small" else 0

    def step_workload(self, layout, active):
        """Token counts of one step, analytic from the layout."""
        b, q, t, p = layout.batch, layout.width, layout.tokens, layout.physical
        front, back = self.exit_layer, self.num_layers - self.exit_layer
        live = sum(w for w, a in zip(layout.widths, active) if a)
        finished = sum(w for w, a in zip(layout.widths, active) if not a)
        counts = self.counts()
        return dict(
            front_physical_tokens=b * q if front else 0, back_physical_tokens=p, back_logical_tokens=live,
            active_tokens=live, finished_row_tokens=finished,
            front_layer_token_work=front * b * q, back_layer_token_work=back * p,
            full_back_layer_token_work=back * b * q,
            # Static path: tokens added to reach the padded count, on every suffix layer.
            suffix_padding_tokens=p - t,
            gdn_conv_padded_tokens=0,  # the suffix conv runs on the packed tokens
            wide_attention_padded_tokens=(b * layout.max_width - t) * counts["wide_attention"]["suffix"],
            moe_kernel_padded_tokens=self.moe_padding(p) * counts["moe"]["suffix"],
            moe_front_path=self.moe_path(b * q) if front else None, moe_back_path=self.moe_path(p),
            max_width=layout.max_width)

    def _pre_hook(self, index, state, module, args, kwargs):
        if index == self.exit_layer:
            hidden = args[0] if args else kwargs.pop("hidden_states")
            if state.timer:
                state.timer.mark("front_forward")
            state.resolve(hidden)
            hidden = state.layout.compact(hidden)
            if state.timer:
                state.timer.mark("compact")
        else:
            hidden = args[0] if args else kwargs.pop("hidden_states")
            if hidden.shape[:2] != (1, state.layout.tokens):
                raise RuntimeError(f"suffix layer {index} expected the packed sequence, got {tuple(hidden.shape)}")
        if len(args) > 1 and args[1] is not None:
            raise NotImplementedError("per-layer decoder inputs are not packed")
        kwargs["position_embeddings"] = state.pack(kwargs.get("position_embeddings"))
        kwargs["position_ids"] = state.pack(kwargs.get("position_ids"))
        kwargs["attention_mask"] = None
        kwargs["past_key_values"] = state.view
        return (hidden, *args[1:]), kwargs

    def _static_pre_hook(self, state, module, args, kwargs):
        """Static path, at the first suffix layer: the runner computes the whole
        suffix; the layers' stubs then hand its results to the model's loop."""
        hidden = args[0] if args else kwargs.pop("hidden_states")
        if state.timer:
            state.timer.mark("front_forward")
        if len(args) > 1 and args[1] is not None:
            raise NotImplementedError("per-layer decoder inputs are not packed")
        state.resolve(hidden)
        layer_kwargs = dict(kwargs, attention_mask=None, position_ids=None, past_key_values=state.view)
        state.results = self.runner.run(state, hidden, layer_kwargs)
        return (hidden, *args[1:]), kwargs

    @contextmanager
    def split(self, layout, cache, transaction, timer=None, outputs=(), decide=None):
        """Reroute the suffix layers of one forward; everything is undone on exit.

        ``outputs``: layers whose output a forward hook reads (the drafter's
        taps); the static path keeps those and the last layer's. ``layout``
        None with ``decide``: the layout is ``decide(h)`` of the front's
        output ``h`` at the first suffix layer (``state.layout`` after the
        forward); needs ``L_e >= 1``.
        """
        if layout is None and (decide is None or self.exit_layer < 1):
            raise ValueError("a deferred layout needs decide() and at least one front layer")
        if layout is not None and layout.static and self.runner is None:
            raise ValueError("a StaticLayout needs SplitExecutor(..., graphs=True)")
        state = _StepState(self, layout, cache, transaction, timer, outputs, decide)
        static = state.runner is not None
        handles, patched = [], []
        try:
            if static:
                handles.append(self.layers[self.exit_layer].register_forward_pre_hook(
                    partial(self._static_pre_hook, state), with_kwargs=True))
            for index in self.suffix:
                layer = self.layers[index]
                if static:
                    patched.append((layer, layer.__dict__.get("forward", _MISSING)))
                    state.forwards[index] = layer.forward
                    layer.forward = partial(_static_stub, index, state)
                    if index in self.moe:
                        handles.append(_router(layer).register_forward_hook(partial(_route_padding, state)))
                else:
                    handles.append(layer.register_forward_pre_hook(partial(self._pre_hook, index, state),
                                                                   with_kwargs=True))
                if index in self.gdn:
                    mixer = layer.linear_attn
                    patched.append((mixer, mixer.__dict__.get("forward", _MISSING)))
                    mixer.forward = partial(packed_gdn_forward, mixer, state)
            if timer:
                handles.append(self.norm.register_forward_pre_hook(lambda *_: timer.mark("back_forward")))
            yield state
        finally:
            for handle in handles:
                handle.remove()
            for module, previous in reversed(patched):
                if previous is _MISSING:
                    del module.forward
                else:
                    module.forward = previous
            state.packed.clear()
            state.results = {}

    @contextmanager
    def boundaries(self, timer):
        """Full-width forward with the same front/back/head marks, for diagnostics."""
        handles = [self.layers[self.exit_layer].register_forward_pre_hook(lambda *_: timer.mark("front_forward")),
                   self.norm.register_forward_pre_hook(lambda *_: timer.mark("back_forward"))]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()


_MISSING = object()
