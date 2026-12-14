"""Flash attention over per-row KV lengths without packing/copying the KV.

Each request owns one page, backed by its existing preallocated cache. Torch's
bundled FlashAttention accepts strided [page, token, head, dim] storage and a
per-row used length. Only the small query is packed; KV stays in place.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

PAGE_MULTIPLE = 256


def page_capacity(length):
    return (length + PAGE_MULTIPLE - 1) // PAGE_MULTIPLE * PAGE_MULTIPLE


@dataclass
class PagedKV:
    buffers: list
    lengths: list[int]
    metadata: dict
    role: str
    # Graph path (rect_graphs): (cu_q, cu_k, used, pages) in fixed device storage,
    # ``lengths`` unused; the key bound is the capacity, each row reads its own length.
    fixed: tuple = None

    def attend(self, query, *, causal, window=None, scale=None):
        from . import fastpath

        keys, values = self.buffers
        batch, heads, width, dim = query.shape
        capacity = keys.shape[2]
        if dim > 256:
            return self._attend_wide(query, causal=causal, window=window, scale=scale)
        if query.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("batch flash requires fp16/bf16")
        if self.fixed is not None:
            (cu_q, cu_k, used, pages), longest = self.fixed, capacity
        else:
            cache_key = (str(query.device), width, capacity, tuple(self.lengths))
            if cache_key not in self.metadata:
                device = query.device
                self.metadata[cache_key] = (
                    torch.arange(batch + 1, device=device, dtype=torch.int32) * width,
                    torch.arange(batch + 1, device=device, dtype=torch.int32) * capacity,
                    torch.tensor(self.lengths, device=device, dtype=torch.int32),
                    torch.arange(batch, device=device, dtype=torch.int32)[:, None],
                )
            cu_q, cu_k, used, pages = self.metadata[cache_key]
            longest = max(self.lengths)
        q = query.transpose(1, 2).reshape(batch * width, heads, dim)
        # Flash windows are inclusive. The draft's mask uses distance < W.
        left = -1 if window is None else window - 1
        right = 0 if causal else left
        result = torch.ops.aten._flash_attention_forward(
            q, keys.transpose(1, 2), values.transpose(1, 2),
            cu_q, cu_k, width, longest, 0.0, causal, False,
            scale=scale, window_size_left=left, window_size_right=right,
            # The bundled kernel's automatic split-KV path produced wrong
            # results at 8k on this stack. One split matches the math oracle
            # and keeps the reduction independent of the batch composition.
            seqused_k=used, block_table=pages, num_splits=1,
        )[0]
        fastpath._count(f"attention:flash_paged_{self.role}")
        return result.reshape(batch, width, heads, dim)

    def _attend_wide(self, query, *, causal, window, scale):
        """Heads wider than the flash kernel takes (Gemma-4 full attention, 512).

        Same form as fastpath's folded GQA: the query heads of one KV head
        become extra queries, so K and V are read where they are stored. The
        per-row lengths go into one bool mask per device and forward.
        """
        from torch.nn import functional as F
        from . import fastpath

        keys, values = self.buffers
        batch, heads, width, dim = query.shape
        groups = heads // keys.shape[1]
        end = max(self.lengths)
        cache_key = ("wide", str(query.device), width, groups, causal, window, tuple(self.lengths))
        if cache_key not in self.metadata:
            device = query.device
            used = torch.tensor(self.lengths, device=device)[:, None, None]
            kpos = torch.arange(end, device=device)[None, None, :]
            qpos = used - width + torch.arange(width, device=device)[None, :, None]
            mask = kpos < used
            if causal:
                mask = mask & (kpos <= qpos)
            if window is not None:
                mask = mask & (qpos - kpos < window)
                if not causal:
                    mask = mask & (kpos - qpos < window)
            # One request, one token: every stored key is visible.
            self.metadata[cache_key] = None if bool(mask.all()) else mask.repeat(1, groups, 1)[:, None]
        folded = query.reshape(batch, keys.shape[1], groups * width, dim)
        out = F.scaled_dot_product_attention(folded, keys[:, :, :end], values[:, :, :end],
            attn_mask=self.metadata[cache_key], scale=scale)
        fastpath._count(f"attention:masked_paged_{self.role}")
        return out.reshape(batch, heads, width, dim).transpose(1, 2)


def attach_paged_kv(key, buffers, lengths, metadata, role, enabled):
    # CPU correctness tests use the explicit mask. CUDA runs requesting
    # flash do not silently fall back if the paged kernel is unavailable.
    if enabled and key.is_cuda:
        key._dflash_paged_kv = PagedKV(buffers, list(lengths), metadata, role)
    return key
