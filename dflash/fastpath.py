"""Target kernel paths that keep a 16-token verify at the price of a forward.

A verify is one target forward over ``block_size`` query tokens against the
same cached context an AR step reads once. Stock transformers makes it far
more expensive than that, for two reasons that have nothing to do with the
extra tokens:

Attention
    ``create_causal_mask`` only drops the mask for ``q == 1`` or ``q == kv``,
    so a cached verify always carries a bool ``[1, 1, q, kv]`` mask. A mask
    disables GQA in ``sdpa_attention_forward`` (K and V are copied once per
    query head, every layer, every verify) and sends SDPA to the mem-efficient
    kernel. Measured on Qwen3-8B shapes at S=128k, 36 layers: AR 27 ms, verify
    453 ms. The flash kernel inside torch already does what a verify needs --
    GQA without a copy, and a causal mask aligned to the *end* of the key
    sequence when ``q != kv`` -- but ``F.scaled_dot_product_attention`` refuses
    to dispatch to it for ``is_causal`` with ``q != kv`` because its documented
    mask is aligned to the start. Calling the kernel directly gives the verify
    mask with no mask tensor: 49 ms on the same shapes.

    Heads wider than 256 (Gemma-4's full-attention layers, 512) cannot use the
    flash kernel at all, masked or not, so there both AR and verify pay the
    K/V copy. Folding the query heads that share a KV head into the query
    axis removes the copy and is exact.

    A sliding-window layer's prefill arrives as a full ``S x S`` mask, which
    costs ``S / window`` times the scores the layer needs. The varlen flash
    kernel takes the window as an argument and skips the rest.

MoE experts
    The default ``grouped_mm`` path hands the whole ``[num_experts, ...]``
    weight to a grouped GEMM in transposed layout; per call that costs about
    the same for 1 token as for 16 (1.7 vs 2.5 ms per layer on 35B shapes) and
    is why the 35B AR step is host-bound. For a handful of tokens it is
    cheaper to run two batched GEMMs over just the experts that were hit,
    read in place (a Triton kernel; torch can only do it by copying them out).
    Above that, torch's grouped_mm on sm86 is a host loop (an ``item()`` and
    one ``mm`` per expert: 20480 host reads per 35B verify forward, the GPU
    idle for most of it), so those calls go to vLLM's fused MoE kernel, which
    sorts the tokens by expert on the device.

Everything here is installed on the target only, and serves the AR baseline
and the verify alike: a path that is only faster for one of them would not be
a comparison.
"""

from __future__ import annotations

from contextlib import contextmanager
import weakref

import torch
from torch.nn import functional as F
from transformers.integrations.moe import (
    ALL_EXPERTS_FUNCTIONS,
    grouped_mm_experts_forward,
)
from transformers.integrations.sdpa_attention import (
    sdpa_attention_forward,
    use_gqa_in_sdpa,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

EXPERTS_KEY = "dflash_small_batch"
# The smallest number of (token, expert) pairs that goes to grouped_mm: a call
# with T tokens routed top-k each takes the small path below when
# T * top_k < MAX_DENSE_PAIRS and grouped_mm when T * top_k >= MAX_DENSE_PAIRS.
# Past that the dense form computes mostly zero-weighted products (its T * U
# work overtakes the expert reads at ~24 tokens on 35B shapes); a prefill
# stays on grouped_mm. 256 = top-8 at T >= 32. Records before 2026-10-17 used
# 512 with ">" (T * top_k > 512 went to grouped_mm); passing 512 here does not
# reproduce that boundary exactly (T * top_k == 512 now takes grouped_mm).
MAX_DENSE_PAIRS = 256
MOE_DISPATCH_COMPARATOR = ">="
# The kernel of the calls at or above the threshold (the "large" path):
#   fused       vLLM's Triton fused MoE (fused_experts): tokens sorted by expert on
#               the device, two grouped GEMMs, no host round trip.
#   grouped_mm  transformers' grouped_mm_experts_forward: on sm86 torch runs it as a
#               host loop over experts. Every record before 2026-10-17 used it.
MOE_LARGE_KERNELS = ("fused", "grouped_mm")
MOE_LARGE_KERNEL = "fused"
MOE_PATHS = ("small", *MOE_LARGE_KERNELS)
# The AR run's optional override (``forced_moe_path``): every expert call of its
# decode steps takes this path whatever T. None: the threshold rule.
MOE_FORCED_PATH = None
_FLASH_MAX_HEAD_DIM = 256


def set_max_dense_pairs(value: int) -> None:
    """Set the grouped_mm threshold for every later expert call in this process."""
    global MAX_DENSE_PAIRS
    value = int(value)
    if value < 1:
        raise ValueError(f"MoE dense-pair threshold must be positive, got {value}")
    MAX_DENSE_PAIRS = value


def set_moe_large_kernel(name: str) -> None:
    """Set the kernel of the calls at or above the threshold for every later expert call."""
    global MOE_LARGE_KERNEL
    if name not in MOE_LARGE_KERNELS:
        raise ValueError(f"MoE large-path kernel must be one of {MOE_LARGE_KERNELS}, got {name!r}")
    MOE_LARGE_KERNEL = name


def moe_path(num_tokens: int, top_k: int, threshold: int | None = None, large: str | None = None) -> str:
    """Which expert path a call with ``num_tokens`` tokens takes when no other
    fallback applies: ``small`` or the large-path kernel (``fused`` or
    ``grouped_mm``). ``small_batch_experts_forward`` decides with this function,
    so the workload report cannot disagree with it. Inside ``forced_moe_path``
    a call without an explicit threshold takes the forced path."""
    if MOE_FORCED_PATH is not None and threshold is None and large is None:
        return MOE_FORCED_PATH
    threshold = MAX_DENSE_PAIRS if threshold is None else threshold
    return (large or MOE_LARGE_KERNEL) if num_tokens * top_k >= threshold else "small"


@contextmanager
def forced_moe_path(name):
    """Every expert call inside takes ``name`` (a ``MOE_PATHS`` entry; None: no override). The AR run's
    explicit exception (``--ar-moe-path fused``): its T = B decode calls stay off the small path, whose
    ``torch.unique`` no CUDA graph can capture."""
    global MOE_FORCED_PATH
    if name is not None and name not in MOE_PATHS:
        raise ValueError(f"forced MoE path must be one of {MOE_PATHS}, got {name!r}")
    previous, MOE_FORCED_PATH = MOE_FORCED_PATH, name
    try:
        yield
    finally:
        MOE_FORCED_PATH = previous


def _vllm_version():
    from importlib import metadata
    try:
        return metadata.version("vllm")
    except metadata.PackageNotFoundError:
        return None


def moe_dispatch_policy(threshold: int | None = None, large: str | None = None) -> dict:
    """The threshold and large-path kernel (default: the current ones) as recorded in plans, manifests and summaries."""
    threshold = MAX_DENSE_PAIRS if threshold is None else threshold
    large = large or MOE_LARGE_KERNEL
    return dict(max_dense_pairs=threshold, comparator=MOE_DISPATCH_COMPARATOR,
                small_path=f"T * top_k < {threshold}", large_path=f"T * top_k >= {threshold}", large_kernel=large,
                large_kernel_source=(f"vllm {_vllm_version()} fused_experts" if large == "fused"
                                     else "transformers grouped_mm_experts_forward"),
                tokens="T = input tokens of that expert call (all rows of the forward, flattened)")

_flash_ok: dict = {}
_mask_checks: dict = {}
# Which path served each call, by name; read by the record and the tests.
counters: dict = {}


def _count(name: str) -> None:
    counters[name] = counters.get(name, 0) + 1


def _flash_kernel():
    return torch.ops.aten._scaled_dot_product_flash_attention


def flash_causal_supported(device) -> bool:
    """Whether torch's flash kernel aligns ``is_causal`` to the end for q != kv.

    That alignment is a property of the bundled kernel, not of any documented
    API, so it is checked against a masked reference on the device it will run
    on rather than assumed from the torch version.
    """
    device = torch.device(device)
    if device.type != "cuda":
        return False
    if device not in _flash_ok:
        try:
            generator = torch.Generator(device="cpu").manual_seed(0)
            shape = lambda h, n: torch.randn(  # noqa: E731
                1, h, n, 64, generator=generator
            ).to(device, torch.bfloat16)
            query, key, value = shape(4, 5), shape(2, 37), shape(2, 37)
            mask = _block_causal_mask(5, 37, device)
            reference = F.scaled_dot_product_attention(
                query,
                key.repeat_interleave(2, 1),
                value.repeat_interleave(2, 1),
                attn_mask=mask,
            )
            out = _flash_kernel()(query, key, value, 0.0, True, False)[0]
            unmasked = _flash_kernel()(query, key, value, 0.0, False, False)[0]
            error = (out.float() - reference.float()).abs().max().item()
            contrast = (unmasked.float() - reference.float()).abs().max().item()
            _flash_ok[device] = error < 2e-2 and contrast > 10 * error
        except Exception:
            _flash_ok[device] = False
    return _flash_ok[device]


def _block_causal_mask(q_length: int, kv_length: int, device) -> torch.Tensor:
    query_position = kv_length - q_length + torch.arange(q_length, device=device)
    return (
        torch.arange(kv_length, device=device)[None, :] <= query_position[:, None]
    )[None, None]


def _is_block_causal(mask: torch.Tensor, q_length: int, kv_length: int) -> bool:
    """Whether ``mask`` is exactly "all of the cache, causal within the block".

    The model builds one mask per forward and hands the same tensor to every
    layer of a kind, so the check (one device-to-host read) runs once per
    forward, not once per layer.
    """
    entry = _mask_checks.get(id(mask))
    if entry is not None and entry[0]() is mask:
        return entry[1]
    result = (
        mask.dtype == torch.bool
        and mask.dim() == 4
        and mask.shape[1] == 1
        and mask.shape[-2:] == (q_length, kv_length)
        and bool(
            (mask == _block_causal_mask(q_length, kv_length, mask.device)).all()
        )
    )
    if len(_mask_checks) > 16:
        _mask_checks.clear()
    _mask_checks[id(mask)] = (weakref.ref(mask), result)
    return result


def _is_window_causal(mask: torch.Tensor, length: int, window: int) -> bool:
    """Whether ``mask`` is exactly causal with ``window`` keys per query, no cache."""
    entry = _mask_checks.get(id(mask))
    if entry is not None and entry[0]() is mask:
        return entry[1]
    result = False
    if mask.dtype == torch.bool and mask.dim() == 4 and mask.shape == (1, 1, length, length):
        position = torch.arange(length, device=mask.device)
        distance = position[:, None] - position[None, :]
        result = bool((mask[0, 0] == ((distance >= 0) & (distance < window))).all())
    if len(_mask_checks) > 16:
        _mask_checks.clear()
    _mask_checks[id(mask)] = (weakref.ref(mask), result)
    return result


def flash_window_supported(device) -> bool:
    """Whether the bundled varlen flash kernel honours ``window_size_left``."""
    device = torch.device(device)
    key = ("window", device)
    if device.type != "cuda":
        return False
    if key not in _flash_ok:
        try:
            generator = torch.Generator(device="cpu").manual_seed(0)
            shape = lambda h: torch.randn(  # noqa: E731
                1, h, 37, 64, generator=generator
            ).to(device, torch.bfloat16)
            query, k, v = shape(4), shape(2), shape(2)
            position = torch.arange(37, device=device)
            distance = position[:, None] - position[None, :]
            reference = F.scaled_dot_product_attention(
                query, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1),
                attn_mask=(distance >= 0) & (distance < 5),
            )
            out = _flash_window(query, k, v, 5, None).transpose(1, 2)
            causal = F.scaled_dot_product_attention(
                query, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), is_causal=True
            )
            error = (out.float() - reference.float()).abs().max().item()
            contrast = (causal.float() - reference.float()).abs().max().item()
            _flash_ok[key] = error < 2e-2 and contrast > 10 * error
        except Exception:
            _flash_ok[key] = False
    return _flash_ok[key]


def _flash_window(query, key, value, window, scale):
    """One request, no cache: causal attention over the last ``window`` keys.

    The kernel skips the key blocks outside the window, where a masked SDPA
    computes all ``S x S`` scores and discards most of them.
    """
    length = query.shape[2]
    bounds = torch.tensor([0, length], device=query.device, dtype=torch.int32)
    out = torch.ops.aten._flash_attention_forward(
        query[0].transpose(0, 1).contiguous(),
        key[0].transpose(0, 1).contiguous(),
        value[0].transpose(0, 1).contiguous(),
        bounds, bounds, length, length, 0.0, True, False,
        scale=scale, window_size_left=window - 1, window_size_right=0,
    )[0]
    return out[None]


def fast_sdpa_attention_forward(
    module,
    query,
    key,
    value,
    attention_mask,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    position_bias=None,
    **kwargs,
):
    """``sdpa_attention_forward`` with the two shortcuts described above.

    Falls through to the stock function for every case it does not recognise,
    so installing it cannot change which positions a query attends to.
    """
    q_length, kv_length = query.shape[2], key.shape[2]
    causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
    groups = getattr(module, "num_key_value_groups", 1)
    plain = (
        position_bias is None
        and dropout == 0.0
        and causal
        and query.shape[1] == key.shape[1] * groups
        and key.shape[-1] == value.shape[-1]
    )
    if (
        plain
        and attention_mask is not None
        and 1 < q_length < kv_length
        and key.shape[-1] <= _FLASH_MAX_HEAD_DIM
        and query.dtype in (torch.bfloat16, torch.float16)
        and flash_causal_supported(query.device)
        and _is_block_causal(attention_mask, q_length, kv_length)
    ):
        _count("attention:flash_block_causal")
        out = _flash_kernel()(query, key, value, 0.0, True, False, scale=scaling)[0]
        return out.transpose(1, 2).contiguous(), None

    window = kwargs.get("sliding_window")
    if (
        plain
        and window is not None
        and attention_mask is not None
        and query.shape[0] == 1
        and q_length == kv_length > window
        and key.shape[-1] <= _FLASH_MAX_HEAD_DIM
        and query.dtype in (torch.bfloat16, torch.float16)
        and flash_window_supported(query.device)
        and _is_window_causal(attention_mask, q_length, window)
    ):
        # A sliding-window layer's prefill.
        _count("attention:flash_window")
        return _flash_window(query, key, value, window, scaling), None

    if (
        plain
        and groups > 1
        and not use_gqa_in_sdpa(attention_mask, key, value)
        and (
            q_length == 1
            if attention_mask is None
            else attention_mask.dim() == 4 and attention_mask.shape[1] == 1
        )
    ):
        # Query head h reads KV head h // groups, so the `groups` heads of one
        # KV head become `groups * q` queries against K and V as stored.
        _count("attention:folded_gqa")
        batch, heads = query.shape[:2]
        folded = query.reshape(batch, key.shape[1], groups * q_length, -1)
        mask = (
            None
            if attention_mask is None
            else attention_mask.repeat(1, 1, groups, 1)
        )
        out = F.scaled_dot_product_attention(
            folded, key, value, attn_mask=mask, scale=scaling
        )
        out = out.reshape(batch, heads, q_length, -1)
        return out.transpose(1, 2).contiguous(), None

    _count("attention:stock")
    return sdpa_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=dropout,
        scaling=scaling,
        is_causal=is_causal,
        position_bias=position_bias,
        **kwargs,
    )


def _sdpa_dispatch(module, query, key, value, attention_mask, dropout=0.0,
                   scaling=None, is_causal=None, **kwargs):
    # Batch caches explicitly advertise row lengths and physical pages.
    # This also serves the drafter, without changing its single-request path.
    paged = getattr(key, "_dflash_paged_kv", None)
    if paged is not None:
        if dropout or kwargs.get("position_bias") is not None:
            raise ValueError("paged batch flash does not support dropout or position bias")
        causal = getattr(module, "is_causal", True) if is_causal is None else is_causal
        return paged.attend(query, causal=causal,
            window=kwargs.get("sliding_window"), scale=scaling), None
    kwargs.update(dropout=dropout, scaling=scaling, is_causal=is_causal)
    if getattr(module, "_dflash_fast_attention", False):
        return fast_sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


_expert_gemm = None


def _triton_expert_gemm():
    """``out[u] = W[experts[u]] @ B[u]``, reading ``W`` where it is stored.

    torch has no batched GEMM over an arbitrary subset of a weight stack: it
    either copies the subset out (two more passes over memory than the product
    needs) or loops ``mm`` from the host. With 16 tokens per expert the product
    is bound by reading the weights, so that copy is two thirds of its cost
    (35B shapes, 56 experts: 1.48 ms per layer against 0.50 ms here).
    """
    global _expert_gemm
    if _expert_gemm is None:
        try:
            import triton
            import triton.language as tl
        except Exception:
            _expert_gemm = False
            return _expert_gemm

        @triton.jit
        def kernel(w_ptr, e_ptr, b_ptr, o_ptr, R, K, stride_b,
                   BR: tl.constexpr, BK: tl.constexpr, BT: tl.constexpr):
            u = tl.program_id(0)
            rows = tl.program_id(1) * BR + tl.arange(0, BR)
            cols = tl.arange(0, BT)
            w_base = w_ptr + tl.load(e_ptr + u).to(tl.int64) * R * K
            b_base = b_ptr + u * stride_b
            acc = tl.zeros((BR, BT), dtype=tl.float32)
            for k0 in range(0, K, BK):
                ks = k0 + tl.arange(0, BK)
                a = tl.load(
                    w_base + rows[:, None] * K + ks[None, :],
                    mask=(rows[:, None] < R) & (ks[None, :] < K), other=0.0,
                )
                b = tl.load(
                    b_base + ks[:, None] * BT + cols[None, :],
                    mask=ks[:, None] < K, other=0.0,
                )
                acc += tl.dot(a.to(tl.float32), b.to(tl.float32))
            tl.store(
                o_ptr + (u * R + rows[:, None]) * BT + cols[None, :],
                acc.to(o_ptr.dtype.element_ty), mask=rows[:, None] < R,
            )

        def run(weight, experts, rhs):
            """weight [E, R, K]; experts int32 [U]; rhs [K, BT] or [U, K, BT]."""
            count, (rows, inner), width = experts.numel(), weight.shape[1:], rhs.shape[-1]
            out = torch.empty((count, rows, width), device=weight.device, dtype=weight.dtype)
            with torch.cuda.device(weight.device):
                kernel[(count, triton.cdiv(rows, 32))](
                    weight, experts, rhs, out, rows, inner,
                    0 if rhs.dim() == 2 else inner * width,
                    BR=32, BK=64, BT=width,
                )
            return out

        _expert_gemm = run
    return _expert_gemm


_fused = None


def _vllm_fused_experts():
    """vLLM's fused_experts and its activation enum, imported once."""
    global _fused
    if _fused is None:
        import os
        saved = dict(os.environ)
        try:
            from vllm.model_executor.layers.fused_moe import fused_experts
            from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        finally:
            # The import sets process defaults for vLLM's own engine (inductor and
            # Triton autotune caches, NVML device check). fused_experts reads none of
            # them, and the rest of the process keeps its environment.
            os.environ.clear()
            os.environ.update(saved)
        _fused = (fused_experts, MoEActivation)
    return _fused


def fused_activation(module):
    """The vLLM gated activation equal to the module's ``_apply_gate``; None when there is none."""
    from transformers.activations import GELUTanh, SiLUActivation
    from transformers.integrations import moe
    if getattr(type(module), "_apply_gate", None) is not getattr(moe, "_default_apply_gate", object()):
        return None  # a model-specific gate (clamps, interleaved halves): not act(gate) * up
    if isinstance(module.act_fn, (SiLUActivation, torch.nn.SiLU)):
        return "SILU"
    if isinstance(module.act_fn, GELUTanh):
        return "GELU_TANH"
    return None


def _fused_supported(module, hidden_states):
    return (fused_activation(module) is not None and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and module.gate_up_proj.dtype == hidden_states.dtype
            and module.gate_up_proj.stride(-1) == 1 and module.down_proj.stride(-1) == 1)


def fused_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """vLLM's fused MoE: ``gate_up_proj`` [E, 2I, H] and ``down_proj`` [E, H, I] as stored,
    the gate half first, the routing weights applied in the second GEMM."""
    fused_experts, activation = _vllm_fused_experts()
    # Triton launches on the current device; a sharded target's layer may live elsewhere.
    with torch.cuda.device(hidden_states.device):
        return fused_experts(hidden_states.contiguous(), self.gate_up_proj, self.down_proj,
                             top_k_weights.float(), top_k_index.to(torch.int32),
                             activation=getattr(activation, fused_activation(self)))


def small_batch_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Experts for a few tokens: the experts hit, two batched GEMMs.

    Every token runs through every expert that any token was routed to, and
    the routing weights (zero where a token was not routed) pick the terms
    that count. For 16 tokens that is a few times more arithmetic than needed
    and none of it matters: the cost is reading the expert weights, once per
    distinct expert.
    """
    num_tokens, top_k = top_k_index.shape
    path = moe_path(num_tokens, top_k)
    if (self.has_bias or not self.has_gate or self.is_transposed
            or (path == "fused" and hidden_states.is_cuda and not _fused_supported(self, hidden_states))):
        _count("experts:grouped_mm_fallback")
        return grouped_mm_experts_forward(
            self, hidden_states, top_k_index, top_k_weights
        )
    if path == "fused":
        if not hidden_states.is_cuda:
            # CPU tests: transformers' grouped_mm stands in for the Triton kernel
            _count("experts:fused_cpu_reference")
            return grouped_mm_experts_forward(
                self, hidden_states, top_k_index, top_k_weights
            )
        _count("experts:fused")
        return fused_experts_forward(self, hidden_states, top_k_index, top_k_weights)
    if path == "grouped_mm":
        _count("experts:grouped_mm")
        return grouped_mm_experts_forward(
            self, hidden_states, top_k_index, top_k_weights
        )
    device = hidden_states.device
    if num_tokens == 1:
        # top-k indices of one token are distinct already
        experts = top_k_index[0]
        route = top_k_weights[0].float()[:, None]
    else:
        experts, inverse = torch.unique(top_k_index, return_inverse=True)
        route = torch.zeros(
            (experts.numel(), num_tokens), dtype=torch.float32, device=device
        )
        tokens = torch.arange(num_tokens, device=device)[:, None]
        route[inverse, tokens.expand_as(inverse)] = top_k_weights.float()

    gemm = (
        _triton_expert_gemm()
        if device.type == "cuda"
        # tl.dot multiplies in TF32: exact for half-precision inputs, not fp32
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and self.gate_up_proj.dtype == hidden_states.dtype
        and self.gate_up_proj.is_contiguous()
        and self.down_proj.is_contiguous()
        else False
    )
    if gemm:
        _count("experts:triton")
        # the kernel's token axis is a compile-time width; pad to it
        width = max(16, 1 << (num_tokens - 1).bit_length())
        rhs = hidden_states.new_zeros((hidden_states.shape[1], width))
        rhs[:, :num_tokens] = hidden_states.t()
        ids = experts.to(torch.int32)
        projected = gemm(self.gate_up_proj, ids, rhs)
        # [experts, 2 * intermediate, tokens] -> gate on the last axis, as
        # the model's own _apply_gate expects
        projected = self._apply_gate(projected.transpose(1, 2))
        projected = gemm(self.down_proj, ids, projected.transpose(1, 2).contiguous())
        projected = projected[:, :, :num_tokens]
    else:
        _count("experts:gathered")
        projected = torch.matmul(self.gate_up_proj[experts], hidden_states.t())
        projected = self._apply_gate(projected.transpose(1, 2))
        projected = torch.matmul(self.down_proj[experts], projected.transpose(1, 2))
    out = torch.einsum("edt,et->td", projected.float(), route)
    return out.to(hidden_states.dtype)


def install(target, *, attention: bool = True, experts: bool = True) -> dict:
    """Switch a target's attention and expert modules to the paths above.

    Returns what was installed, for the record. The drafter is never touched:
    its attention modules do not carry the flag ``_sdpa_dispatch`` looks for.
    """
    report = {
        "attention": "stock",
        "attention_modules": 0,
        "flash_block_causal": None,
        "experts": "stock",
        "experts_modules": 0,
        "experts_previous": None,
        "experts_kernel": None,
    }
    if attention:
        implementations = set()
        for module in target.modules():
            config = getattr(module, "config", None)
            if (
                hasattr(module, "q_proj")
                and hasattr(module, "o_proj")
                and hasattr(config, "_attn_implementation")
                # vision/audio towers share the class shape; leave them alone
                and hasattr(module, "layer_idx")
            ):
                implementations.add(config._attn_implementation)
                if config._attn_implementation == "sdpa":
                    module._dflash_fast_attention = True
                    report["attention_modules"] += 1
        if report["attention_modules"]:
            ALL_ATTENTION_FUNCTIONS["sdpa"] = _sdpa_dispatch
            report["attention"] = "fast"
            devices = {p.device for p in target.parameters()}
            report["flash_block_causal"] = all(
                flash_causal_supported(device) for device in devices
            )
        report["attention_implementations_seen"] = sorted(map(str, implementations))
    if experts:
        ALL_EXPERTS_FUNCTIONS.register(EXPERTS_KEY, small_batch_experts_forward)
        installed = []
        for module in target.modules():
            if hasattr(module, "gate_up_proj") and hasattr(module, "has_gate"):
                previous = module.config._experts_implementation
                if previous not in ("grouped_mm", EXPERTS_KEY):
                    # the large-batch fallback here is grouped_mm; a model
                    # loaded on another path keeps it
                    continue
                if previous != EXPERTS_KEY:
                    report["experts_previous"] = previous
                module.config._experts_implementation_internal = EXPERTS_KEY
                report["experts_modules"] += 1
                installed.append(module)
        if report["experts_modules"]:
            report["experts"] = "fast"
            report["experts_kernel"] = (
                "triton" if _triton_expert_gemm() else "gathered"
            )
            # Read at call time: a later set_max_dense_pairs changes it.
            report["experts_dispatch_at_install"] = moe_dispatch_policy()
            if MOE_LARGE_KERNEL == "fused":
                unsupported = sorted({f"{type(m).__name__}({type(getattr(m, 'act_fn', None)).__name__})"
                                      for m in installed if not (m.has_gate and not m.has_bias
                                                                 and not m.is_transposed and fused_activation(m))})
                if unsupported:
                    raise NotImplementedError(f"the fused MoE kernel has no form of {unsupported}; "
                                              "use the grouped_mm large-path kernel")
                if any(p.is_cuda for p in target.parameters()):
                    _vllm_fused_experts()  # import errors surface at load, not in the first verify
                report["experts_large_kernel"] = "fused"
            else:
                report["experts_large_kernel"] = "grouped_mm"
    return report
