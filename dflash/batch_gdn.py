"""Gated-delta-rule recurrence for the batched engine's decode forwards.

A cached verify is 16 tokens. Transformers sends every ``seq_len > 1`` call to
the chunked kernel, which is built for a prefill and costs about seven times a
fused recurrence at that width; and the engine used to undo rejected tokens by
re-running the whole mixer token by token. Both are replaced here by one
recurrent kernel that can stop each row at its own length:

``prefix``
    The verify computes outputs only and leaves the cached state untouched.
    Once acceptance is known the same kernel advances each row's state by its
    accepted prefix, in place. That is the state the verify loop held after
    that token (same kernel, same operations, bitwise), obtained without
    storing the other fifteen.
``snapshot``
    The verify stores the state after every token and the commit gathers one
    per row. 2 MiB per row, layer and token on Qwen3.5 shapes.

The AR decode goes through the same kernel so that a baseline step and a
verify step differ only in what they are fed. Finished rows get length 0,
which freezes their state without a copy.

The convolution needs no kernel: the verify's conv input already holds the
old window followed by the block, so the window after ``kept`` tokens is a
gather.
"""
from __future__ import annotations

import importlib

import torch

from . import fastpath

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments use the torch reference below
    triton = None

MODES = ("prefix", "snapshot", "replay")
_MODULES = ("transformers.models.qwen3_5.modeling_qwen3_5",
            "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
# The transaction of the decode forward in flight, if any.
_active = None


if triton is not None:
    @triton.heuristics({
        'STORE_O': lambda args: args['o'] is not None,
        'STORE_HT': lambda args: args['ht'] is not None,
        'STORE_HS': lambda args: args['hs'] is not None,
        'IS_VARLEN': lambda args: args['lengths'] is not None,
    })
    @triton.jit(do_not_specialize=['T'])
    def _recurrence_kernel(q, k, v, g, beta, o, h0, ht, hs, lengths, scale, T,
                           HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
                           BK: tl.constexpr, BV: tl.constexpr,
                           STORE_O: tl.constexpr, STORE_HT: tl.constexpr,
                           STORE_HS: tl.constexpr, IS_VARLEN: tl.constexpr):
        # Same arithmetic as FLA's fused_recurrent_gated_delta_rule (scalar
        # gate, head-wise beta, l2-normalised q/k); added: a per-row step
        # count, optional outputs, and the per-token state store.
        i_v, i_nh = tl.program_id(0), tl.program_id(1)
        i_n, i_hv = i_nh // HV, i_nh % HV
        bos = (i_n * T).to(tl.int64)
        steps = T
        if IS_VARLEN:
            steps = tl.load(lengths + i_n)
        o_k = tl.arange(0, BK)
        o_v = i_v * BV + tl.arange(0, BV)
        mask_k = o_k < K
        mask_v = o_v < V
        mask_h = mask_k[:, None] & mask_v[None, :]
        o_h = o_k[:, None] * V + o_v[None, :]

        p_q = q + (bos * HV + i_hv) * K + o_k
        p_k = k + (bos * HV + i_hv) * K + o_k
        p_v = v + (bos * HV + i_hv) * V + o_v
        p_g = g + bos * HV + i_hv
        p_beta = beta + bos * HV + i_hv
        if STORE_O:
            p_o = o + (bos * HV + i_hv) * V + o_v
        if STORE_HS:
            p_hs = hs + (bos * HV + i_hv) * K * V + o_h

        b_h = tl.load(h0 + i_nh * K * V + o_h, mask=mask_h, other=0).to(tl.float32)
        for _ in tl.range(0, steps):
            b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
            b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
            b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
            b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            b_q = b_q * scale
            b_beta = tl.load(p_beta).to(tl.float32)
            b_h *= tl.exp(tl.load(p_g).to(tl.float32))
            b_v = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))
            b_h += b_k[:, None] * b_v
            if STORE_O:
                b_o = tl.sum(b_h * b_q[:, None], 0)
                tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
            if STORE_HS:
                tl.store(p_hs, b_h, mask=mask_h)
            p_q += HV * K
            p_k += HV * K
            p_v += HV * V
            p_g += HV
            p_beta += HV
            if STORE_O:
                p_o += HV * V
            if STORE_HS:
                p_hs += HV * K * V
        if STORE_HT:
            tl.store(ht + i_nh * K * V + o_h, b_h, mask=mask_h)


def _reference(q, k, v, g, beta, state, lengths, output, final, snapshots):
    """Torch form of the kernel, for CPU tests."""
    def unit(x):
        x = x.float()
        return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)
    steps = q.shape[1]
    q, k, v, g, beta = unit(q) * q.shape[-1] ** -0.5, unit(k), v.float(), g.float(), beta.float()
    h = state.float()
    out = v.new_empty(v.shape) if output else None
    for t in range(steps):
        new = h * g[:, t].exp()[..., None, None]
        delta = (v[:, t] - (new * k[:, t, :, :, None]).sum(-2)) * beta[:, t, :, None]
        new = new + k[:, t, :, :, None] * delta[:, :, None, :]
        if output:
            out[:, t] = (new * q[:, t, :, :, None]).sum(-2)
        h = new if lengths is None else torch.where((lengths > t)[:, None, None, None], new, h)
        if snapshots is not None:
            snapshots[:, t] = h
    if final is not None:
        final.copy_(h)
    return out


def recurrence(q, k, v, g, beta, state, *, lengths=None, output=True, final=None, snapshots=None):
    """Advance ``state`` [B, HV, K, V] over q/k [B, T, HV, K], v [B, T, HV, V],
    g/beta [B, T, HV]. Row ``i`` runs ``lengths[i]`` steps (all T when None);
    outputs and snapshots beyond a row's length are left unwritten.
    ``final`` may be ``state`` itself."""
    out_dtype = v.dtype
    if q.device.type != 'cuda' or triton is None:
        out = _reference(q, k, v, g, beta, state, lengths, output, final, snapshots)
        return out.to(out_dtype) if output else None
    if state.dtype != torch.float32:
        raise TypeError(f"GDN state must be float32, got {state.dtype}")
    q, k, v, g, beta = (x.contiguous() for x in (q, k, v, g, beta))
    rows, steps, heads, key_dim = k.shape
    value_dim = v.shape[-1]
    block_v = min(8, triton.next_power_of_2(value_dim))
    out = torch.empty_like(v) if output else None
    # Triton launches on the current device, which on a sharded target is
    # not the one these tensors live on.
    with torch.cuda.device(state.device):
        _recurrence_kernel[(triton.cdiv(value_dim, block_v), rows * heads)](
            q=q, k=k, v=v, g=g, beta=beta, o=out, h0=state, ht=final, hs=snapshots, lengths=lengths,
            scale=key_dim ** -0.5, T=steps, HV=heads, K=key_dim, V=value_dim,
            BK=triton.next_power_of_2(key_dim), BV=block_v, num_warps=1, num_stages=3)
    return out


class GDNPrefixTransaction:
    """One decode forward's GDN state changes, committed per row.

    ``lengths`` known before the forward (AR: 1 for live rows, 0 for finished)
    are applied in the forward itself. With ``lengths=None`` the forward is a
    verify: states stay as they were until ``commit(kept)``.
    """
    def __init__(self, cache, *, mode="prefix", lengths=None, deferred=False):
        if mode not in ("prefix", "snapshot"):
            raise ValueError(f"unknown GDN rollback mode: {mode}")
        self.mode = mode
        self.deferred = deferred
        self.lengths = lengths
        self.states = [layer for layer in cache.layers if hasattr(layer, 'recurrent_states')]
        self.frozen = lengths is not None and not all(lengths)
        self.entries = []
        self._conv = None
        self._on = {}

    def __enter__(self):
        global _active
        _active = self
        return self

    def __exit__(self, *exc):
        global _active
        _active = None

    def _lengths(self, device, lengths=None):
        key = str(device)
        if key not in self._on:
            self._on[key] = torch.tensor(self.lengths if lengths is None else lengths,
                                         device=device, dtype=torch.int32)
        return self._on[key]

    def conv(self, full):
        self._conv = full

    def conv_update(self, original, hidden_states, conv_state, *args, **kwargs):
        if not self.frozen:
            return original(hidden_states, conv_state, *args, **kwargs)
        before = conv_state.clone()
        out = original(hidden_states, conv_state, *args, **kwargs)
        live = self._lengths(conv_state.device) > 0
        conv_state.copy_(torch.where(live[:, None, None], conv_state, before))
        return out

    def recur(self, q, k, v, g, beta, state):
        fastpath._count("gdn:batch_recurrent")
        if not self.deferred:
            lengths = self._lengths(state.device) if self.frozen else None
            return recurrence(q, k, v, g, beta, state, lengths=lengths, final=state), state
        snapshots = None
        if self.mode == "snapshot":
            snapshots = state.new_empty((q.shape[0], q.shape[1], *state.shape[1:]))
        out = recurrence(q, k, v, g, beta, state, snapshots=snapshots)
        # Layout kept for the memory profiler: [2] inputs, [3] saved states.
        self.entries.append((None, self.states[len(self.entries)],
                             [q, k, v, g, beta, self._conv], [] if snapshots is None else [snapshots]))
        self._conv = None
        # The cache copies the returned state onto itself: nothing changes yet.
        return out, state

    def commit(self, kept):
        self._on.clear()
        for _, layer, (q, k, v, g, beta, conv), saved in self.entries:
            state = layer.recurrent_states[0]
            lengths = self._lengths(state.device, kept)
            if saved:
                index = (lengths.long() - 1).clamp_min(0)
                chosen = saved[0][torch.arange(len(kept), device=state.device), index]
                state.copy_(torch.where((lengths > 0)[:, None, None, None], chosen, state))
            else:
                recurrence(q, k, v, g, beta, state, lengths=lengths, output=False, final=state)
            window = layer.conv_states[0]
            index = lengths.long()[:, None] + torch.arange(window.shape[-1], device=window.device)
            window.copy_(conv.gather(2, index[:, None].expand(-1, conv.shape[1], -1)))
        self.entries.clear()


def _dispatch_recurrence(original):
    def dispatch(query, key, value, g, beta, initial_state=None, output_final_state=False, **kwargs):
        if _active is None or initial_state is None:
            return original(query, key, value, g=g, beta=beta, initial_state=initial_state,
                            output_final_state=output_final_state, **kwargs)
        return _active.recur(query, key, value, g, beta, initial_state)
    return dispatch


def _dispatch_conv(original):
    def dispatch(hidden_states, *args, **kwargs):
        if _active is not None and _active.deferred:
            _active.conv(hidden_states)
        return original(hidden_states, *args, **kwargs)
    return dispatch


def _dispatch_conv_update(original):
    def dispatch(hidden_states, conv_state, *args, **kwargs):
        if _active is None:
            return original(hidden_states, conv_state, *args, **kwargs)
        return _active.conv_update(original, hidden_states, conv_state, *args, **kwargs)
    return dispatch


def install():
    """Route the GDN entry points through the transaction in flight.

    Re-checked on every call: the names are module globals that tests swap,
    and outside a transaction each wrapper is the function it wraps.
    """
    for name in _MODULES:
        module = importlib.import_module(name)
        for attribute, wrap in (("torch_chunk_gated_delta_rule", _dispatch_recurrence),
                                ("torch_recurrent_gated_delta_rule", _dispatch_recurrence),
                                ("causal_conv1d_fn", _dispatch_conv),
                                ("causal_conv1d_update", _dispatch_conv_update)):
            current = getattr(module, attribute)
            if not getattr(current, "_dflash_gdn", False):
                wrapped = wrap(current)
                wrapped._dflash_gdn = True
                wrapped.__wrapped__ = current
                setattr(module, attribute, wrapped)
