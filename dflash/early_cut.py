"""Early-cut detectors for the split verify: the widths come from the target's own front output.

Both run inside the verify forward, at the first suffix layer ``L_e``
(``SplitExecutor.split(..., decide=...)``): the first ``L_e`` decoder layers
see the whole ``[B, q]`` block, the detector reads ``h_{L_e}`` of every row,
the host reads the per-row widths back (one device sync, mid-forward) and the
remaining layers run each live row's retained prefix, packed.

``ProbeCutter`` (``--mode probe``)
    The multiset linear probe (visualization_layer_repr/multiset_s100x2n200_
    20261106/probe; exported by queue/probe_cb32/export_probe.py). Row ``j``
    (1 <= j <= q - 2) of the block [anchor, d_1 .. d_{q-1}] has input ``d_j``;
    its score is a logistic model of PCA-32 of the standardized ``h_l(j)`` and
    F0 = (j / (q-1), (j / (q-1))^2, drafter log p(d_j), drafter entropy,
    drafter top-1 - top-2 logit margin), the drafter terms from the logits row
    that proposed ``d_j``. Rule ``theta`` (default): ``K`` = the first row with
    score > theta (none: q); rows >= K leave: width ``K``. Rule ``price``
    (agent_reco recommendation 1): the score is the first-reject hazard
    ``h = sigmoid(score)``, the survival ``S_j = prod_{i<=j} (1 - h_i)`` the
    chance that d_1 .. d_j are all accepted; over the step's live rows the
    global top-N of ``S`` maximizing ``(r + sum S) / (a + b * tokens + ovh)``
    stays (``tokens`` = the front's ``B q`` at ``f = L_e / L`` of the layers
    plus the suffix's packed widths at ``1 - f``), each row keeping the prefix
    before its first row outside the top-N (all in: q). The cut price follows
    the load: more live rows, more cut.
``FaserCutter`` (``--mode faser``)
    FASER early exit (arXiv 2604.20503) at one layer ``l``: the logit lens of
    row ``i`` (target final norm + LM head on ``h_l(i)``) ranks the next draft
    ``d_{i+1}``; rank >= K_l flags the row, and every row after the first
    flagged one leaves: width ``i + 1`` (none: q). The lens runs on all q - 1
    rows of every row of the batch in the model dtype.

Finished rows (scheduler spare slots) take ``finished_width``. The detector's
work (the drafter statistics after the draft, the projection or the lens at
the boundary, the host read-back) is inside ``decode_s``.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import draft_stats, survival

# Drafter rows per chunk of the full-vocabulary statistics (bounds the fp32 temporaries: rows x V x 4 bytes).
_DRAFT_CHUNK = 64
_LENS_CHUNK = 128


class _Cutter:
    kind = None
    layer = None

    def __init__(self):
        self.reset()

    def reset(self):
        """Per run: the totals ``run_batch`` reports."""
        self.stats = dict(decide_s=0.0, readback_s=0.0, layout_s=0.0, steps=0, draft_s=0.0)

    def drafted(self, logits, block, draft_ids=None):
        """After the draft: ``logits`` [B, q-1, V] of the drafter (target head device), ``block`` [B, q];
        ``draft_ids`` [B, q-1]: the drafts' indices into ``logits`` when they are not ``block[:, 1:]`` (a drafter
        with its own vocabulary, e.g. DSpark: its logits incl. the Markov term, the draft-vocabulary index)."""
        self._block = block

    def decide(self, hidden, live, finished_width, layout_of):
        """``hidden`` [B, q, H]: the front's output. Returns the step's layout (``layout_of(widths)``)."""
        started = time.perf_counter()
        width = hidden.shape[1]
        cut = self._widths(hidden, live=live, finished_width=finished_width)  # [B] device tensor, K in [1, q]
        read = time.perf_counter()
        values = cut.tolist()  # the mid-forward device sync
        got = time.perf_counter()
        widths = [int(k) if a else finished_width for k, a in zip(values, live)]
        if any(not 1 <= w <= width for w in widths):
            raise RuntimeError(f"{self.kind}: widths out of [1, {width}]: {widths}")
        layout = layout_of(widths)
        done = time.perf_counter()
        self.stats["decide_s"] += done - started
        self.stats["readback_s"] += got - read
        self.stats["layout_s"] += done - got
        self.stats["steps"] += 1
        self.last = dict(widths=widths, detector_s=read - started, readback_s=got - read, layout_s=done - got)
        return layout

    def describe(self):
        raise NotImplementedError


class ProbeCutter(_Cutter):
    kind = "probe"

    STATS_IMPLS = ("single_pass", "torch")
    RULES = ("theta", "survival", "price")

    def __init__(self, params, device, draft_device, stats_impl="single_pass", rule="theta", cost=None):
        """``stats_impl``: the drafter statistics by ``dflash.draft_stats`` (one read of the logits; default) or
        by the earlier multi-pass fp32 torch code (``torch``; the 2026-11-11 first B32 probe runs).

        ``rule``: ``theta`` (the first row over the exported theta), ``survival`` (the first row whose survival
        falls below the exported ``s_surv``; agent_reco recommendation 4) or ``price`` (the load-aware global top-N
        of the survival; needs ``cost`` = dict(a=ms, b=ms per verify input token, ovh=ms of the split path),
        the step-cost fit ``a + b * tokens`` of queue/probe_cb32/pass_cost_fit.py -- not D-cut's profiled
        table, whose intercept misses the fixed costs)."""
        super().__init__()
        if stats_impl not in self.STATS_IMPLS:
            raise ValueError(f"stats_impl must be one of {self.STATS_IMPLS}")
        if rule not in self.RULES:
            raise ValueError(f"rule must be one of {self.RULES}")
        if (rule == "price") != (cost is not None):
            raise ValueError("the price rule needs the step cost (a, b, ovh), and only it takes one")
        self.stats_impl = stats_impl
        self.rule = rule
        self.cost = None
        if cost is not None:
            self.cost = {k: float(cost[k]) for k in ("a", "b", "ovh")}
            if self.cost["a"] <= 0 or self.cost["b"] <= 0 or self.cost["ovh"] < 0:
                raise ValueError(f"step cost: need a > 0, b > 0, ovh >= 0, got {self.cost}")
        p = np.load(params, allow_pickle=False)
        self.params = str(params)
        self.layer = int(p["layer"])
        self.num_layers = int(p["num_layers"])
        self.block_size = int(p["block_size"])
        self.theta = float(p["theta"])
        self.budget = float(p["budget"])
        self.lam = float(p["lam"])
        self.device = torch.device(device)
        self.draft_device = torch.device(draft_device)
        f32 = lambda name: torch.tensor(p[name], dtype=torch.float32, device=self.device)  # noqa: E731
        self.mu, self.comps = f32("mu"), f32("comps")
        self.med = float(p["med"])
        self.mean, self.std = f32("mean"), f32("std")
        beta = torch.tensor(p["beta"], dtype=torch.float32, device=self.device)
        self.bias, self.weights = float(beta[0]), beta[1:]
        self.reproduces = bool(p["reproduces"])
        # Exports of queue/probe_cb32/export_probe_survival.py (agent_reco #4): the drafter features with the
        # cumulative terms (dflash.survival.DRAFTER_FEATURES), an MLP head, the survival rule's threshold.
        files = set(p.files)
        self.n_drafter = int(p["n_drafter"]) if "n_drafter" in files else 5
        if self.n_drafter not in (5, len(survival.DRAFTER_FEATURES)):
            raise ValueError(f"probe parameters: {self.n_drafter} drafter features")
        self.head = str(p["head"]) if "head" in files else "logistic"
        self.s_surv = float(p["s_surv"]) if "s_surv" in files else None
        if rule == "survival" and self.s_surv is None:
            raise ValueError(f"{params}: the survival rule needs an export with s_surv (export_probe_survival.py)")
        width = self.comps.shape[1] + self.n_drafter
        if self.head == "mlp":
            self.mlp = [(f32(f"mlp_w{i}"), f32(f"mlp_b{i}")) for i in range(3)]
            if self.mlp[0][0].shape[0] != width:
                raise ValueError(f"probe parameters: MLP input {self.mlp[0][0].shape[0]}, features {width}")
        elif self.head != "logistic":
            raise ValueError(f"probe parameters: head {self.head}")
        elif self.weights.numel() != width:
            raise ValueError(f"probe parameters: {self.weights.numel()} weights, PCA-k + {self.n_drafter} = {width}")
        if self.mean.numel() != width:
            raise ValueError(f"probe parameters: standardization of {self.mean.numel()} features, expected {width}")

    def drafted(self, logits, block, draft_ids=None):
        """Per draft d_j (j = 1..q-1): log p, entropy, top1-top2 margin of the logits row that proposed it
        (``draft_ids``: the drafts' indices into ``logits`` when the drafter has its own vocabulary)."""
        started = time.perf_counter()
        b, n, _ = logits.shape
        flat = logits.reshape(b * n, -1)
        drafts = (block[:, 1:] if draft_ids is None else draft_ids).reshape(-1).to(flat.device)
        if self.stats_impl == "single_pass":
            out = draft_stats.stats(flat, drafts)
            self._draft = out.view(b, n, 3).to(self.device, non_blocking=True)
            self.stats["draft_s"] += time.perf_counter() - started
            return
        out = torch.empty((b * n, 3), dtype=torch.float32, device=flat.device)
        for a in range(0, b * n, _DRAFT_CHUNK):
            z = flat[a:a + _DRAFT_CHUNK].float()
            lse = torch.logsumexp(z, -1)
            top = z.topk(2, dim=-1).values
            p = torch.softmax(z, -1)
            out[a:a + _DRAFT_CHUNK, 0] = z.gather(-1, drafts[a:a + _DRAFT_CHUNK, None])[:, 0] - lse
            out[a:a + _DRAFT_CHUNK, 1] = lse - (p * z).sum(-1)
            out[a:a + _DRAFT_CHUNK, 2] = top[:, 0] - top[:, 1]
            del z, p
        self._draft = out.view(b, n, 3).to(self.device, non_blocking=True)
        self.stats["draft_s"] += time.perf_counter() - started

    def scores(self, hidden):
        """[B, q-2] probe scores of rows j = 1..q-2."""
        q = hidden.shape[1]
        h = hidden[:, 1:q - 1].to(self.device, torch.float32)
        pcs = ((h - self.mu) / self.med) @ self.comps
        drafter = survival.drafter_features(self._draft, q)[..., :self.n_drafter]
        x = torch.cat((pcs, drafter), -1)
        z = torch.nan_to_num((x - self.mean) / self.std)
        if self.head == "mlp":
            for i, (w, b) in enumerate(self.mlp):
                z = z @ w + b
                if i < 2:
                    z = torch.nn.functional.gelu(z)
            return z[..., 0]
        return self.bias + z @ self.weights

    def survival(self, scores):
        """[B, q-2] P(d_1 .. d_j all accepted) from the first-reject hazards sigmoid(score) of rows 1..j."""
        return survival.survival(scores)

    def _widths(self, hidden, live=None, finished_width=1):
        q = hidden.shape[1]
        if q != self.block_size:
            raise ValueError(f"probe trained on blocks of {self.block_size}, got {q}")
        scores = self.scores(hidden)
        if self.rule == "price":
            return self._price_widths(scores, q, live, finished_width)
        flag = self.survival(scores) < self.s_surv if self.rule == "survival" else scores > self.theta
        first = flag.int().argmax(-1) + 1  # row j of the first flag
        return torch.where(flag.any(-1), first, torch.full_like(first, q))

    def _price_widths(self, scores, q, live, finished_width):
        """The global top-N of the live rows' survival under the step cost. No host sync: ``live`` goes to the
        device by a pinned non-blocking copy, and N* stays on the device until decide()'s read-back."""
        rows, n = scores.shape
        live = [True] * rows if live is None else [bool(x) for x in live]
        r = sum(live)
        if not r:
            return torch.full((rows,), q, dtype=torch.long, device=scores.device)
        mask = survival.host_mask(live, scores.device)
        # A finished row's survival -1: sorted after every live one, and taking it only lowers the objective.
        surv = torch.where(mask[:, None], self.survival(scores), -1.0)
        f = self.layer / self.num_layers
        a, b, ovh = self.cost["a"], self.cost["b"], self.cost["ovh"]
        # Tokens: the front's whole [B, q] block at f of the layers; the suffix's anchors of the live rows, the
        # finished rows' widths and the N kept drafts at 1 - f. Committed: one token per live row + sum of S kept.
        fixed = a + ovh + b * f * rows * q + b * (1 - f) * (r + (rows - r) * finished_width)
        return survival.top_n(surv, r, fixed, b * (1 - f), q)[0]

    def describe(self):
        out = dict(kind=self.kind, params=self.params, layer=self.layer, num_layers=self.num_layers,
                   block_size=self.block_size, theta=self.theta, budget=self.budget, lam=self.lam,
                   pca_k=int(self.comps.shape[1]), reproduces_offline_confusion=self.reproduces,
                   device=str(self.device), drafter_stats=self.stats_impl, cut_rule=self.rule, head=self.head,
                   drafter_features=list(survival.DRAFTER_FEATURES[:self.n_drafter]), s_surv=self.s_surv,
                   rule="K = first row j in 1..q-2 with score > theta (none: q); width K")
        if self.rule == "survival":
            out["rule"] = ("K = first row j in 1..q-2 with prod_{i<=j} (1 - sigmoid(score_i)) < s_surv (none: q); "
                           "width K")
        if self.rule == "price":
            out.update(cost=self.cost, theta_used=False,
                       rule=("S_j = prod_{i<=j} (1 - sigmoid(score_i)); over the live rows the global top-N of S "
                             "maximizing (r + sum S) / (a + ovh + b * (f B q + (1 - f) (suffix tokens + N))), "
                             "f = L_e / L; width = the first row j outside the top-N (all in: q)"))
        return out


class FaserCutter(_Cutter):
    kind = "faser"

    def __init__(self, layer, k, norm, head):
        super().__init__()
        self.layer = int(layer)
        self.k = float(k)
        self.norm, self.head = norm, head

    def _widths(self, hidden, live=None, finished_width=1):
        b, q, d = hidden.shape
        device = self.head.weight.device
        h = hidden[:, :q - 1].reshape(-1, d)
        drafts = self._block[:, 1:].reshape(-1).to(device)
        rank = torch.empty(h.shape[0], dtype=torch.float32, device=device)
        for a in range(0, h.shape[0], _LENS_CHUNK):
            z = self.head(self.norm(h[a:a + _LENS_CHUNK].to(device)))
            rank[a:a + _LENS_CHUNK] = (z > z.gather(-1, drafts[a:a + _LENS_CHUNK, None])).sum(-1).float()
            del z
        flag = (rank >= self.k).view(b, q - 1)
        first = flag.int().argmax(-1) + 1  # row i flagged: rows 0..i stay
        return torch.where(flag.any(-1), first, torch.full_like(first, q))

    def describe(self):
        return dict(kind=self.kind, layer=self.layer, k=self.k, lens="target final norm + LM head, model dtype",
                    rule="rank_d(i) >= K_l flags row i; width = first flagged i + 1 (none: q)")


class PolicyCutter(_Cutter):
    """``--mode policy``: the first-rejection policy ``pi_theta(r | s)`` of ``dflash.rejection_policy`` (CE or
    CE + GRPO / CE + expected reward; train/train_policy.py). At the boundary ``L_e = l`` it reads ``h_l`` of rows
    0 .. q-2 of every row of the batch (row ``k - 1`` judges draft ``d_k``) and the drafter's log p / entropy /
    margin of ``d_1 .. d_{q-1}``; ``K = R_hat = argmax_r pi_theta(r | s)`` (``decode='bayes'``: the action of the
    highest expected reward ``sum_r pi(r) 2^{-|a - r|}``); width ``K`` (anchor + ``K - 1`` drafts)."""

    kind = "policy"
    DECODES = ("argmax", "bayes")

    def __init__(self, params, device, decode="argmax"):
        super().__init__()
        from . import rejection_policy
        if decode not in self.DECODES:
            raise ValueError(f"decode must be one of {self.DECODES}")
        self.rp = rejection_policy
        self.device = torch.device(device)
        self.net, ckpt = rejection_policy.load(params, self.device)
        self.params = str(params)
        self.decode = decode
        self.layer = int(ckpt["layer"])
        self.num_layers = int(ckpt["num_layers"])
        self.block_size = int(ckpt["block_size"])
        self.stage = ckpt.get("stage")
        self.cfg = ckpt.get("cfg")
        self._draft = None

    def drafted(self, logits, block, draft_ids=None):
        if not self.net.use_draft:
            return
        started = time.perf_counter()
        b, n, _ = logits.shape
        drafts = (block[:, 1:] if draft_ids is None else draft_ids).reshape(-1).to(logits.device)
        out = draft_stats.stats(logits.reshape(b * n, -1), drafts)
        self._draft = out.view(b, n, 3).to(self.device, non_blocking=True)
        self.stats["draft_s"] += time.perf_counter() - started

    @torch.no_grad()
    def _widths(self, hidden, live=None, finished_width=1):
        q = hidden.shape[1]
        if q != self.block_size:
            raise ValueError(f"policy trained on blocks of {self.block_size}, got {q}")
        h = hidden[:, :q - 1].to(self.device) if self.net.use_hidden else None
        logp = torch.log_softmax(self.net(h, self._draft), -1)
        return self.rp.decide(logp, self.decode)

    def describe(self):
        return dict(kind=self.kind, params=self.params, layer=self.layer, num_layers=self.num_layers,
                    block_size=self.block_size, stage=self.stage, cfg=self.cfg, decode=self.decode,
                    config=self.net.config, device=str(self.device),
                    rule=("K = argmax_r pi(r | h_0..h_{q-2} at L_e, drafter stats of d_1..d_{q-1}); width K"
                          if self.decode == "argmax" else "K = argmax_a sum_r pi(r) 2^-|a - r|; width K"))
