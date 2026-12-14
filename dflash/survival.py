"""Survival allocation shared by the early-cut probe (``--probe-cut-rule price``) and the learned D-cut selector.

A detector's per-row score is read as the first-reject hazard ``h_j = sigmoid(score_j)`` of draft ``d_j``
(the hazard label: trained on rows ``j <= tau + 1`` with ``y = [j == tau + 1]``); the survival
``S_j = prod_{i<=j} (1 - h_i) = P(d_1 .. d_j all accepted)`` is the expected committed token that keeping
``d_j`` buys. Over one step's live rows the kept drafts are the global top-N of ``S``, with ``N`` maximizing

    (committed base + sum of the top-N S) / (fixed ms + slope ms * N)

(visualization_batch/probe_faser_cb32_20261111/agent_reco/RECOMMENDATIONS.md, recommendations 1 and 2). As ``S``
falls along a row, the top-N is a prefix of every row: a row keeps ``d_1 .. d_{j-1}``, ``j`` its first draft
outside the top-N (all of its scored drafts in: the whole block). Everything stays on the device.
"""
from __future__ import annotations

import torch

# The learned D-cut's drafter-only features of row j (input d_j), j = 1 .. q-2, in this order.
DRAFTER_FEATURES = ("pos", "pos2", "draft_logp_d", "draft_entropy", "draft_margin", "cum_logp", "prefix_min_logp",
                    "prev_logp")


def survival(scores):
    """[..., m] hazard logits -> [..., m] survival, monotone non-increasing along the last axis."""
    return torch.cumprod(1.0 - torch.sigmoid(scores), -1)


def drafter_features(draft, block_size):
    """``draft`` [B, >= q-2, 3]: drafter log p / entropy / top1-top2 margin of d_1 .. (the logits row that proposed
    each draft). Returns [B, q-2, 8] of ``DRAFTER_FEATURES`` for rows j = 1 .. q-2 (position j / (q - 1); the
    cumulative and prefix-minimum log p over d_1 .. d_j; d_{j-1}'s log p, 0 at j = 1)."""
    rows = block_size - 2
    d = draft[:, :rows].float()
    logp = d[..., 0]
    j = torch.arange(1, rows + 1, device=d.device, dtype=torch.float32) / (block_size - 1)
    pos = torch.stack((j, j * j), -1).expand(d.shape[0], -1, -1)
    prev = torch.cat((logp.new_zeros(d.shape[0], 1), logp[:, :-1]), 1)
    extra = torch.stack((logp.cumsum(1), logp.cummin(1).values, prev), -1)
    return torch.cat((pos, d, extra), -1)


def top_n(surv, committed, fixed, slope, full):
    """Global top-N of ``surv`` [rows, m] (rows outside the allocation: -1, never taken) maximizing
    ``(committed + sum) / (fixed + slope * N)``. Returns (widths [rows] long: the first row j in 1..m outside the
    top-N, ``full`` when all m are in; N* (0-d); the sum of S over the top-N (0-d)), all on the device."""
    rows, m = surv.shape
    values, order = surv.reshape(-1).sort(descending=True, stable=True)
    gain = torch.cat((values.new_zeros(1), values.cumsum(0)))
    count = torch.arange(gain.numel(), device=gain.device, dtype=gain.dtype)
    keep = ((committed + gain) / (fixed + slope * count)).argmax()
    rank = torch.empty_like(order)
    rank[order] = torch.arange(order.numel(), device=order.device)
    out = (rank >= keep).view(rows, m)
    first = out.int().argmax(-1) + 1
    widths = torch.where(out.any(-1), first, torch.full_like(first, full))
    return widths, keep, gain.index_select(0, keep.view(1))[0]  # not gain[keep]: a tensor index syncs


_MASKS = {}


def host_mask(live, device):
    """[rows] bool on ``device`` from a host list, without a sync: cached per (pattern, device) -- the live rows
    change only when a row finishes or is admitted -- and built by a pinned non-blocking copy (a pageable one
    syncs, and a pinned allocation per step costs more than the selection)."""
    key = (tuple(bool(x) for x in live), str(device))
    mask = _MASKS.get(key)
    if mask is None:
        if len(_MASKS) > 4096:
            _MASKS.clear()
        cuda = torch.device(device).type == "cuda"
        mask = torch.tensor(key[0], dtype=torch.bool, pin_memory=cuda).to(device, non_blocking=True)
        _MASKS[key] = mask
    return mask
