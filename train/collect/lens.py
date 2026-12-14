"""Per-layer readouts and residual-stream geometry of one DFlash verify block.

Hidden-state convention (fixed with the user, 2026-11-03): the *predictor state*
``h_l(j)``, layer l's residual stream at verify position j, whose final-layer
readout decides whether the draft token ``d_{j+1}`` is accepted. Layer index
``l = 0`` is the embedding output (the input of decoder layer 0); ``l = 1..L``
is the output of decoder layer ``l - 1``, the raw residual stream before the
final norm.

Two readouts of every layer:

``logit`` lens
    ``z_l = softcap(W_U · FinalNorm(h_l))`` with the target's own final norm
    and output head, in fp32 (TF32 off). RMSNorm makes its ranking invariant to
    ``||h_l||``: top-1 / top-10 matching is a purely directional measure.
``affine`` lens
    ``FinalNorm(h_l)`` replaced by ``FinalNorm(ȳ + (h_l - x̄_l) A_l)``,
    a ridge regression of the final residual stream on layer l's (the "linear
    shortcut" of Din et al. 2023, a closed-form stand-in for a tuned lens),
    shrunk towards the identity, fitted on prompt positions of the prefill. It
    separates "the information is not there" from "it is there but not in the
    unembedding basis".
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch

TOPK = 10
LENSES = ("logit", "affine")
# Per-(position, layer) lens metrics, stored as f"{lens}_{name}".
LENS_FIELDS = ("rank_d", "rank_t", "margin_dc", "entropy")
# Per-(position, layer) residual-stream geometry, lens-independent.
GEOMETRY_FIELDS = (
    "norm",          # ||h_l||
    "relnorm",       # ||h_l - mu_l|| / median_l (median over calibration positions)
    "cos_final",     # cos(h_l, h_L)
    "cos_final_c",   # cos(h_l - mu_l, h_L - mu_L)
    "dist2_tf",      # ||a - b||^2, a = (h_l - mu_l)/m_l, b = (h_L - mu_L)/m_L
    "radial_tf",     # (||a|| - ||b||)^2: the magnitude share of dist2_tf
    "upd_ratio",     # ||h_l - h_{l-1}|| / ||h_{l-1}||  (NaN at l = 0)
    "dist2_up",      # ||h_l - h_{l-1}||^2
    "radial_up",     # (||h_l|| - ||h_{l-1}||)^2
    "top5_energy",   # share of ||h_l||^2 in its 5 largest coordinates (massive activations)
    "ucos_d",        # cos(FinalNorm(h_l), W_U[d])
    "dcos",          # cos(FinalNorm(h_l), W_U[d] - W_U[c]): the decision axis, d vs its competitor c
)


@contextmanager
def fp32_exact():
    """Full fp32 matmuls inside the block (a TF32 product would blur the near ties)."""
    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(before)


def _entropy(z: torch.Tensor) -> torch.Tensor:
    logp = torch.log_softmax(z, dim=-1)
    p = logp.exp()
    return -torch.where(p > 0, p * logp, torch.zeros_like(p)).sum(-1)


def _cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-30)


class Lens:
    """The target's final norm and output head as an fp32 readout of any layer."""

    def __init__(self, norm: torch.nn.Module, head_weight: torch.Tensor, *, softcap=None,
                 mask_ids=(), device=None):
        self.norm = norm
        self.device = torch.device(device) if device is not None else head_weight.device
        self.weight = head_weight.detach().to(self.device, torch.float32)  # [V, d]
        self.softcap = float(softcap) if softcap else None
        self.mask_ids = (torch.tensor(sorted(set(mask_ids)), device=self.device, dtype=torch.long)
                         if mask_ids else None)
        params = list(norm.parameters()) + list(norm.buffers())
        self.norm_device = params[0].device if params else self.device
        # Calibration, set by calibrate(): mu, median [L+1, d] / [L+1]; affine x̄, ȳ, A.
        self.mu = self.median = None
        self.affine = None

    @property
    def vocab(self) -> int:
        return self.weight.shape[0]

    def mask(self, z: torch.Tensor) -> torch.Tensor:
        """The engine's EOS rule (EOS suppressed unless the run decodes to a natural EOS)."""
        if self.mask_ids is not None:
            z = z.clone()
            z[..., self.mask_ids] = -float("inf")
        return z

    def normed(self, h: torch.Tensor) -> torch.Tensor:
        out = self.norm(h.to(self.norm_device, torch.float32))
        return out.to(self.device, torch.float32)

    def readout(self, normed: torch.Tensor) -> torch.Tensor:
        z = normed @ self.weight.T
        if self.softcap:
            z = torch.tanh(z / self.softcap) * self.softcap
        return self.mask(z)

    def affine_input(self, layer: int, h: torch.Tensor) -> torch.Tensor:
        """Layer l's state mapped onto the final layer's (identity at l = L)."""
        if self.affine is None:
            raise RuntimeError("affine lens not calibrated")
        x_mean, y_mean, A = self.affine
        if layer >= A.shape[0]:
            return h
        return (h - x_mean[layer]) @ A[layer] + y_mean


# ---------------------------------------------------------------------------
# Calibration on prefill positions
# ---------------------------------------------------------------------------

@torch.no_grad()
def calibrate(lens: Lens, samples: list[torch.Tensor], *, affine: bool = True,
              alphas=(1e-3, 1e-2, 1e-1, 1.0), val_frac: float = 0.1, check_positions: int = 256,
              seed: int = 0, log=print) -> dict:
    """Centering statistics and the affine lens from prompt positions.

    ``samples[l]`` holds layer l's residual stream at the same calibration
    positions, ``[n, d]`` on any device. Every layer is regressed on the final
    one; the ridge strength is chosen per layer from ``alphas`` (times the mean
    eigenvalue) on a held-out ``val_frac`` of the positions, then refitted on
    all of them.
    """
    num_layers = len(samples) - 1
    n, d = samples[0].shape
    device = lens.device
    mu = torch.stack([s.to(device, torch.float32).mean(0) for s in samples])
    median = torch.stack([(s.to(device, torch.float32) - mu[i]).norm(dim=-1).median()
                          for i, s in enumerate(samples)])
    lens.mu, lens.median = mu, median
    report = dict(positions=n, hidden_size=d, median_norm=median.tolist(), affine=None)
    if not affine:
        return report
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(n, generator=generator)
    n_val = max(1, int(round(val_frac * n)))
    val, train = order[:n_val].to(device), order[n_val:].to(device)
    Y = samples[num_layers].to(device, torch.float64)

    def fit(X, rows, alpha):
        x_mean, y_mean = X[rows].mean(0), Y[rows].mean(0)
        Xc, Yc = X[rows] - x_mean, Y[rows] - y_mean
        G, C = Xc.T @ Xc, Xc.T @ Yc
        lam = alpha * G.diagonal().mean().clamp_min(1e-30)
        G.diagonal().add_(lam)
        C.diagonal().add_(lam)  # shrink towards A = I, the logit lens
        A = torch.linalg.solve(G, C)
        return x_mean, y_mean, A

    def rel_err(pred, target):
        return float(((target - pred) ** 2).sum() / ((target - target.mean(0)) ** 2).sum().clamp_min(1e-30))

    x_means, As, rows = [], [], []
    for layer in range(num_layers):
        X = samples[layer].to(device, torch.float64)
        identity = rel_err(X[val] - X[train].mean(0) + Y[train].mean(0), Y[val])
        errors = {}
        for alpha in alphas:
            x_mean, y_mean, A = fit(X, train, alpha)
            errors[alpha] = rel_err((X[val] - x_mean) @ A + y_mean, Y[val])
        best = min(errors, key=errors.get)
        x_mean, _, A = fit(X, torch.arange(n, device=device), best)
        x_means.append(x_mean.float())
        As.append(A.float())
        rows.append(dict(layer=layer, alpha=best, val_r2=1 - errors[best], identity_val_r2=1 - identity))
        del X
    lens.affine = (torch.stack(x_means), Y.mean(0).float(), torch.stack(As))
    # Held-out top-1 agreement with the final layer on prompt positions: a check
    # that the affine lens reads out more than the logit lens, not a result.
    check = val[:check_positions].cpu()
    with fp32_exact():
        final_top1 = lens.readout(lens.normed(samples[num_layers][check].to(device, torch.float32))).argmax(-1)
        for layer in range(num_layers):
            h = samples[layer][check].to(device, torch.float32)
            rows[layer]["val_top1_logit"] = float(
                (lens.readout(lens.normed(h)).argmax(-1) == final_top1).float().mean())
            rows[layer]["val_top1_affine"] = float(
                (lens.readout(lens.normed(lens.affine_input(layer, h))).argmax(-1) == final_top1).float().mean())
    report["affine"] = dict(alphas=list(alphas), val_positions=int(n_val), layers=rows)
    if log:
        mid = rows[num_layers // 2]
        log(f"affine lens: {n} positions, mid layer {mid['layer']}: val R2 {mid['val_r2']:.3f} "
            f"(identity {mid['identity_val_r2']:.3f}), top-1 logit {mid['val_top1_logit']:.3f} "
            f"-> affine {mid['val_top1_affine']:.3f}")
    return report


# ---------------------------------------------------------------------------
# One verify block
# ---------------------------------------------------------------------------

def _rank(z: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
    """0-based rank of ``token`` per row (number of strictly larger logits)."""
    return (z > z.gather(-1, token[:, None])).sum(-1)


@torch.no_grad()
def block_metrics(lens: Lens, states: torch.Tensor, final_logits: torch.Tensor,
                  draft_logits: torch.Tensor | None, block_ids: torch.Tensor) -> dict[str, np.ndarray]:
    """Everything the figures read about one verify block.

    ``states``: ``[L+1, W, d]`` predictor states; ``final_logits``: the verify
    output ``[W, V]``; ``draft_logits``: the drafter's ``[W-1, V]`` for
    ``d_1..d_{W-1}``; ``block_ids``: ``[W]`` (anchor, d_1, ..).

    Position ``j``'s draft is ``d = block_ids[j+1]``; ``t`` is the final
    top-1 (the engine's posterior), ``c`` the draft's competitor: ``t`` when the
    draft is wrong, the final runner-up when it is right. The last position
    has no draft; its draft fields are -1 / NaN.
    """
    device = lens.device
    states = states.to(device, torch.float32)
    num_layers = states.shape[0] - 1
    width = states.shape[1]
    has_draft = torch.arange(width, device=device) < width - 1
    with fp32_exact():
        fz = lens.mask(final_logits.to(device, torch.float32))
        top2 = fz.topk(2, dim=-1).indices
        t, runner = top2[:, 0], top2[:, 1]
        ids = block_ids.to(device)
        d = torch.where(has_draft, torch.roll(ids, -1), t)
        c = torch.where(d != t, t, runner)
        out: dict[str, torch.Tensor] = dict(
            block_ids=ids, t=t, d=torch.where(has_draft, d, torch.full_like(d, -1)), c=c,
            final_top10=fz.topk(TOPK, dim=-1).indices,
            final_rank_d=_rank(fz, d), final_entropy=_entropy(fz),
            final_margin_dc=fz.gather(-1, d[:, None])[:, 0] - fz.gather(-1, c[:, None])[:, 0],
        )
        if draft_logits is not None:
            dz = lens.mask(draft_logits.to(device, torch.float32))
            dz = torch.cat([dz, torch.zeros_like(dz[:1])], 0)
            dtop = dz.topk(TOPK, dim=-1)
            logp = torch.log_softmax(dz, -1)
            out.update(draft_top10=torch.where(has_draft[:, None], dtop.indices, -1),
                       draft_logp_d=logp.gather(-1, d[:, None])[:, 0],
                       draft_entropy=_entropy(dz),
                       draft_margin=dtop.values[:, 0] - dtop.values[:, 1],
                       draft_rank_d=_rank(dz, d))
        Wd, Wc = lens.weight[d], lens.weight[c]
        per_layer: dict[str, list] = {f"{lens_name}_{name}": [] for lens_name in LENSES for name in LENS_FIELDS}
        per_layer.update({f"{lens_name}_top10": [] for lens_name in LENSES})
        per_layer.update({name: [] for name in GEOMETRY_FIELDS})
        final = states[num_layers]
        mu = lens.mu if lens.mu is not None else torch.zeros_like(states[:, 0])
        med = lens.median if lens.median is not None else torch.ones(num_layers + 1, device=device)
        b = (final - mu[num_layers]) / med[num_layers]
        for layer in range(num_layers + 1):
            h = states[layer]
            for lens_name in LENSES:
                if lens_name == "affine" and lens.affine is None:
                    for name in LENS_FIELDS:
                        per_layer[f"affine_{name}"].append(torch.full((width,), float("nan"), device=device))
                    per_layer["affine_top10"].append(torch.full((width, TOPK), -1, device=device, dtype=torch.long))
                    continue
                normed = lens.normed(h if lens_name == "logit" else lens.affine_input(layer, h))
                z = lens.readout(normed)
                per_layer[f"{lens_name}_top10"].append(z.topk(TOPK, dim=-1).indices)
                per_layer[f"{lens_name}_rank_d"].append(_rank(z, d).float())
                per_layer[f"{lens_name}_rank_t"].append(_rank(z, t).float())
                per_layer[f"{lens_name}_margin_dc"].append(
                    z.gather(-1, d[:, None])[:, 0] - z.gather(-1, c[:, None])[:, 0])
                per_layer[f"{lens_name}_entropy"].append(_entropy(z))
                if lens_name == "logit":
                    per_layer["ucos_d"].append(_cos(normed, Wd))
                    per_layer["dcos"].append(_cos(normed, Wd - Wc))
            centered = h - mu[layer]
            a = centered / med[layer]
            norm = h.norm(dim=-1)
            per_layer["norm"].append(norm)
            per_layer["relnorm"].append(a.norm(dim=-1))
            per_layer["cos_final"].append(_cos(h, final))
            per_layer["cos_final_c"].append(_cos(centered, final - mu[num_layers]))
            per_layer["dist2_tf"].append(((a - b) ** 2).sum(-1))
            per_layer["radial_tf"].append((a.norm(dim=-1) - b.norm(dim=-1)) ** 2)
            if layer == 0:
                nan = torch.full((width,), float("nan"), device=device)
                per_layer["upd_ratio"].append(nan)
                per_layer["dist2_up"].append(nan)
                per_layer["radial_up"].append(nan)
            else:
                prev = states[layer - 1]
                update = h - prev
                per_layer["upd_ratio"].append(update.norm(dim=-1) / prev.norm(dim=-1).clamp_min(1e-30))
                per_layer["dist2_up"].append((update ** 2).sum(-1))
                per_layer["radial_up"].append((norm - prev.norm(dim=-1)) ** 2)
            per_layer["top5_energy"].append((h ** 2).topk(5, dim=-1).values.sum(-1) / (norm ** 2).clamp_min(1e-30))
        for name, values in per_layer.items():
            out[name] = torch.stack(values, 1)  # [W, L+1] (or [W, L+1, 10])
        # The lens of the last layer is the verify readout itself, up to bf16 vs fp32.
        out["lens_check_top1"] = out["logit_top10"][:, num_layers, 0] == t
    result = {}
    for name, value in out.items():
        value = value.detach().cpu()
        if value.dtype in (torch.int64, torch.int32):
            result[name] = value.numpy().astype(np.int32)
        elif value.dtype == torch.bool:
            result[name] = value.numpy()
        else:
            result[name] = value.numpy().astype(np.float32)
    if "draft_top10" in result:
        last = width - 1
        for name in ("draft_logp_d", "draft_entropy", "draft_margin"):
            result[name][last] = np.nan
        result["draft_rank_d"][last] = -1
    for name in ("final_rank_d", "final_margin_dc"):
        if result[name].dtype == np.float32:
            result[name][width - 1] = np.nan
        else:
            result[name][width - 1] = -1
    for name in ("logit_rank_d", "affine_rank_d", "logit_margin_dc", "affine_margin_dc", "ucos_d", "dcos"):
        result[name][width - 1] = np.nan
    return result
