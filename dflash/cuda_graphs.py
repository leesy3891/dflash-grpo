"""What the CUDA-graph runners of the verify forward share.

``verify_split.SuffixRunner`` (the oracle modes' packed suffix) and
``rect_graphs.RectRunner`` (the rectangular verify of the baseline, the
hardcut and the layer-cut front) capture decoder layers per device segment
and replay them. A graph reads its inputs where its capture read them, so
the values a step's host decides go to fixed device storage first.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


class FieldStore:
    """One device's fixed storage for the per-step fields of a graph runner.

    An int64 and an int32 device buffer, each written once per step from a
    pinned host buffer by an asynchronous copy: no host sync, and a graph that
    read a field during its capture reads the current step's value at replay.
    """

    def __init__(self, device, sizes):
        self.device = torch.device(device)
        cuda = self.device.type == "cuda"
        self.data = tuple(torch.zeros(n, dtype=dtype, device=device)
                          for n, dtype in zip(sizes, (torch.long, torch.int32)))
        self.host = tuple(torch.zeros(t.numel(), dtype=t.dtype, pin_memory=cuda) for t in self.data)
        self.copied = None

    def load(self, values):
        """Write (int64, int32) host tensors; returns their device views."""
        if self.copied is not None:
            self.copied.synchronize()  # the previous step's copy has read the host buffers
        views = []
        for host, data, value in zip(self.host, self.data, values):
            n = value.numel()
            if n > data.numel():
                raise ValueError(f"{n} field entries for a store of {data.numel()}")
            host[:n].copy_(value)
            data[:n].copy_(host[:n], non_blocking=True)
            views.append(data[:n])
        if self.device.type == "cuda":
            self.copied = torch.cuda.Event()
            self.copied.record(torch.cuda.current_stream(self.device))
        return views


@dataclass
class Segment:
    """Consecutive decoder layers on one device: one graph per runner key."""
    device: torch.device
    layers: list


@dataclass
class Graph:
    """One device segment captured once."""
    graph: object
    outputs: dict  # layer -> output, in the graph's pool
    entries: list  # GDN transaction entries; they reference graph or fixed storage only
    counts: dict  # fastpath counter increments of one replay


def segments(layers, indices):
    """``indices`` split into runs of consecutive layers on one device."""
    out = []
    for index in indices:
        device = next(layers[index].parameters()).device
        if out and out[-1].device == device:
            out[-1].layers.append(index)
        else:
            out.append(Segment(device, [index]))
    return out


def sync(devices):
    for device in devices:
        torch.cuda.synchronize(device)


def capturing():
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
