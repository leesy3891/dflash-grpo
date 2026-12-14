"""Drafter statistics of each proposed token in one read of the logits: log p(d), entropy, top-1 - top-2 margin.

``stats(logits, drafts)``: ``logits`` [N, V] (any float dtype, last dim contiguous), ``drafts`` [N] -> [N, 3]
float32. CUDA: a two-stage Triton reduction (per row and vocabulary split: max, second max, sum exp(z - max),
sum exp(z - max) * z; then combined over the splits in torch); elsewhere the same quantities in torch. Equal to
log_softmax / entropy / topk(2) of the fp32 logits up to fp32 rounding.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None

SPLITS = 16
BLOCK = 2048


if triton is not None:
    @triton.jit
    def _partial(x_ptr, stride, V, per_split, m_ptr, m2_ptr, s_ptr, t_ptr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        split = tl.program_id(1)
        splits = tl.num_programs(1)
        start = split * per_split
        end = tl.minimum(start + per_split, V)
        m = -float("inf")
        m2 = -float("inf")
        s = 0.0
        t = 0.0
        for off in range(start, end, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            z = tl.load(x_ptr + row * stride + idx, mask=idx < end, other=-float("inf")).to(tl.float32)
            bmax = tl.max(z, 0)
            # second largest of the block: the max once one occurrence of the max is removed
            first = tl.argmax(z, 0)
            b2 = tl.max(tl.where(tl.arange(0, BLOCK) == first, -float("inf"), z), 0)
            new = tl.maximum(m, bmax)
            m2 = tl.maximum(tl.minimum(m, bmax), tl.maximum(m2, b2))
            scale = tl.exp(m - new)
            e = tl.exp(z - new)
            e = tl.where(z == -float("inf"), 0.0, e)
            s = s * scale + tl.sum(e, 0)
            t = t * scale + tl.sum(e * tl.where(z == -float("inf"), 0.0, z), 0)
            m = new
        out = row * splits + split
        tl.store(m_ptr + out, m)
        tl.store(m2_ptr + out, m2)
        tl.store(s_ptr + out, s)
        tl.store(t_ptr + out, t)


def _reference(z, drafts):
    z = z.float()
    logp = torch.log_softmax(z, -1)
    top = z.topk(2, -1).values
    p = logp.exp()
    entropy = -torch.where(p > 0, p * logp, torch.zeros_like(p)).sum(-1)  # as layer_repr.lens._entropy
    return torch.stack((logp.gather(-1, drafts[:, None])[:, 0], entropy,
                        top[:, 0] - top[:, 1]), -1)


def stats(logits, drafts):
    n, v = logits.shape
    if triton is None or not logits.is_cuda:
        return _reference(logits, drafts)
    x = logits if logits.stride(-1) == 1 else logits.contiguous()
    per_split = -(-v // SPLITS)
    shape = (n, SPLITS)
    m, m2, s, t = (torch.empty(shape, dtype=torch.float32, device=x.device) for _ in range(4))
    # Triton launches on the current device: the logits sit on the target head's card, not necessarily cuda:0.
    with torch.cuda.device(x.device):
        _partial[(n, SPLITS)](x, x.stride(0), v, per_split, m, m2, s, t, BLOCK=BLOCK)
    top = m.max(1, keepdim=True).values
    w = torch.exp(m - top)
    w = torch.where(torch.isfinite(m), w, torch.zeros_like(w))
    S, T = (s * w).sum(1), (t * w).sum(1)
    top = top[:, 0]
    # second max overall: the largest of the other splits' maxima and every split's second max
    second = torch.maximum(m.topk(2, 1).values[:, 1], m2.max(1).values)
    lse = top + S.log()
    zd = x.gather(-1, drafts[:, None])[:, 0].float()
    return torch.stack((zd - lse, lse - T / S, top - second), -1)
