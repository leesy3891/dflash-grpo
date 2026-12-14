"""CE initialization and the CE + GRPO / CE + expected-reward stage of the first-rejection policy.

Stage ``ce``: minimize ``L_CE = -E log pi_theta(R | s)`` on the train split, early-stopped on the val NLL. The best
checkpoint is the initialization and the frozen reference ``pi_ref`` of the second stage.

Stage ``rl`` (one or a grid of configurations, each from the same CE checkpoint):

* ``grpo``: per rollout batch, ``pi_old`` = the current policy (frozen); per state ``a_1 .. a_G ~ pi_old(. | s)`` iid,
  ``u_g = 2^{-|a_g - R|}``, ``A_g = (u_g - mean u) / (std u + eps_num)`` (population std, the group is the G actions of
  one state); then ``--inner-epochs`` passes over the rollout batch in minibatches minimizing
  ``L_CE - lambda_RL * (1/G sum_g min(rho_g A_g, clip(rho_g, 1 - eps, 1 + eps) A_g) - beta KL(pi_theta || pi_ref))``
  with ``rho_g = pi_theta(a_g | s) / pi_old(a_g | s)`` and the KL summed exactly over the 16 actions. ``A_g``,
  ``pi_old`` and ``pi_ref`` are constants of the update.
* ``er``: the same schedule and KL, with the exact ``J_pos = sum_r pi_theta(r | s) u(r, R)`` in place of the
  surrogate (no sampling).
* ``ce``: the same schedule with ``L_CE`` alone (the extra-training control).

Dropout is off in the second stage (``pi_old`` and ``pi_theta`` are the same deterministic function at the first
step of a rollout). Each run keeps the epoch with the best val mean reward of ``R_hat = argmax pi``.

    python train/train_policy.py ce --data <dataset dir> --layer 12 --seed 0 --out <dir>/ce_s0
    python train/train_policy.py rl --data <dataset dir> --layer 12 --init <dir>/ce_s0/policy.pt --method grpo \
        --G 8 16 --lam 0.3 1 3 --beta 0 0.01 0.1 --seed 0 --out <dir>/grid
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dflash import rejection_policy as rp  # noqa: E402

SPLITS = dict(train=0, val=1, test=2)


class Data:
    """The dataset of ``train/extract_traces.py`` on one device: hidden states bf16, drafter features, labels."""

    def __init__(self, root, layer, device, use_hidden=True):
        root = Path(root)
        self.meta = json.loads((root / "dataset.json").read_text())
        split = np.load(root / "meta.npz")["split"]
        self.R = torch.from_numpy(np.load(root / "R.npy").astype(np.int64)).to(device)
        self.draft = torch.from_numpy(np.load(root / "draft.npy")).to(device)
        self.h = None
        if use_hidden:
            raw = np.load(root / f"h_l{layer}.npy", mmap_mode="r")
            self.h = torch.empty(raw.shape, dtype=torch.bfloat16, device=device)
            step = 8192
            for a in range(0, raw.shape[0], step):
                chunk = torch.from_numpy(np.ascontiguousarray(raw[a:a + step]).view(np.int16))
                self.h[a:a + step] = chunk.to(device).view(torch.bfloat16)
        self.idx = {k: torch.from_numpy(np.flatnonzero(split == v)).to(device) for k, v in SPLITS.items()}
        self.hidden_size = int(np.load(root / f"h_l{layer}.npy", mmap_mode="r").shape[-1])
        self.layer = layer

    def batch(self, idx):
        return (None if self.h is None else self.h[idx]), self.draft[idx], self.R[idx]


def make_net(data, args, device):
    net = rp.PolicyNet(data.hidden_size, d_model=args.d_model, layers=args.enc_layers, heads=args.heads,
                       dropout=args.dropout, use_draft=args.use_draft, use_hidden=args.use_hidden,
                       in_dropout=args.in_dropout).to(device)
    tr = data.draft[data.idx["train"]].reshape(-1, data.draft.shape[-1])
    tr = tr[torch.isfinite(tr).all(-1)]
    net.draft_mean.copy_(tr.mean(0))
    net.draft_std.copy_(tr.std(0).clamp(min=1e-6))
    return net


@torch.no_grad()
def predict(net, data, split, bs=4096):
    was = net.training
    net.eval()
    out = []
    for a in range(0, len(data.idx[split]), bs):
        h, d, _ = data.batch(data.idx[split][a:a + bs])
        out.append(F.log_softmax(net(h, d), -1))
    net.train(was)
    return torch.cat(out)


def evaluate(net, data, split, num_layers):
    logp = predict(net, data, split)
    R = data.R[data.idx[split]]
    return rp.metrics(R, rp.decide(logp), logp=logp, num_layers=num_layers, layer=data.layer)


def short(m):
    return {k: round(m[k], 4) for k in ("reward", "accuracy", "mae", "early_error", "late_error", "nll", "mean_K")}


def train_ce(data, args, device, out):
    torch.manual_seed(args.seed)
    net = make_net(data, args, device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    tr = data.idx["train"]
    best, best_state, history, bad = None, None, [], 0
    gen = torch.Generator(device=device).manual_seed(args.seed)
    for epoch in range(args.epochs):
        started = time.time()
        net.train()
        perm = tr[torch.randperm(len(tr), device=device, generator=gen)]
        total = 0.0
        for a in range(0, len(perm), args.batch):
            h, d, R = data.batch(perm[a:a + args.batch])
            loss = F.cross_entropy(net(h, d), R - 1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(R)
        val = evaluate(net, data, "val", args.num_layers)
        history.append(dict(epoch=epoch, train_ce=total / len(perm), val=short(val), seconds=time.time() - started))
        print(json.dumps(history[-1]), flush=True)
        if best is None or val["nll"] < best["nll"]:
            best, best_state, bad = val, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    net.load_state_dict(best_state)
    out.mkdir(parents=True, exist_ok=True)
    rp.save(out / "policy.pt", net, stage="ce", layer=data.layer, num_layers=args.num_layers,
            block_size=rp.NUM_ACTIONS, seed=args.seed, args=vars(args), val=best)
    (out / "train.json").write_text(json.dumps(dict(args=vars(args), history=history,
                                                    val=rp.nan_to_none(best)), indent=1, default=str))
    return best


def train_rl(data, init, cfg, args, device, out):
    """One second-stage run from the CE checkpoint ``init``; ``cfg``: method, G, lam, beta."""
    torch.manual_seed(args.seed)
    net, ckpt = rp.load(init, device)
    ref = copy.deepcopy(net).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    # Dropout off by default: pi_old and pi_theta coincide at the first step of a rollout. --rl-dropout keeps it on
    # for the gradient passes only (pi_old, pi_ref and the evaluation stay deterministic).
    net.train(args.rl_dropout)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    gen = torch.Generator(device=device).manual_seed(args.seed + 1)
    method, G, lam, beta = cfg["method"], cfg.get("G", 0), cfg["lam"], cfg["beta"]
    tr = data.idx["train"]
    best = dict(val=evaluate(net, data, "val", args.num_layers), epoch=-1, rollout=0)
    best_state = copy.deepcopy(net.state_dict())
    history = [dict(epoch=-1, rollout=0, val=short(best["val"]))]
    rollouts = 0

    def checkpoint(epoch, stats, started):
        nonlocal best, best_state
        val = evaluate(net, data, "val", args.num_layers)
        n = max(stats["n"], 1)
        rec = dict(epoch=epoch, rollout=rollouts, **{k: v / n for k, v in stats.items() if k not in ("zero_adv", "n",
                                                                                                    "states")},
                   zero_adv_frac=stats["zero_adv"] / max(stats["states"], 1) if method == "grpo" else None,
                   val=short(val), seconds=time.time() - started)
        history.append(rec)
        print(json.dumps(dict(cfg=cfg, **rec)), flush=True)
        if val["reward"] > best["val"]["reward"]:
            best = dict(val=val, epoch=epoch, rollout=rollouts)
            best_state = copy.deepcopy(net.state_dict())

    for epoch in range(args.epochs):
        started = time.time()
        perm = tr[torch.randperm(len(tr), device=device, generator=gen)]
        stats = dict(ce=0.0, j=0.0, kl=0.0, clipped=0.0, zero_adv=0.0, n=0, states=0)
        for a in range(0, len(perm), args.rollout):
            roll = perm[a:a + args.rollout]
            h, d, R = data.batch(roll)
            with torch.no_grad():
                logp_ref_all = F.log_softmax(ref(h, d), -1)
                if method == "grpo":
                    was = net.training
                    net.eval()
                    logp_old_all = F.log_softmax(net(h, d), -1)
                    net.train(was)
                    stats["states"] += len(roll)
                    acts = torch.multinomial(logp_old_all.exp(), G, replacement=True, generator=gen) + 1  # [n, G]
                    u = rp.reward(acts, R[:, None])
                    adv = rp.group_advantages(u, args.eps_num)
                    stats["zero_adv"] += (u.std(-1, unbiased=False) == 0).float().sum().item()
            for _ in range(args.inner_epochs):
                order = torch.randperm(len(roll), device=device, generator=gen)
                for b in range(0, len(roll), args.batch):
                    j = order[b:b + args.batch]
                    hj = None if h is None else h[j]
                    logp = F.log_softmax(net(hj, d[j]), -1)
                    ce = F.nll_loss(logp, R[j] - 1)
                    kl = rp.kl_exact(logp, logp_ref_all[j]).mean()
                    if method == "grpo":
                        surr, ratio = rp.grpo_surrogate(logp, logp_old_all[j], acts[j], adv[j], args.clip)
                        J = surr.mean()
                        stats["clipped"] += ((ratio - 1).abs() > args.clip).float().mean().item() * len(j)
                    elif method == "er":
                        J = (logp.exp() * rp.reward_table(R[j])).sum(-1).mean()
                    else:
                        J = torch.zeros((), device=device)
                    loss = ce - lam * (J - beta * kl) if method != "ce" else ce
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    stats["ce"] += ce.item() * len(j)
                    stats["j"] += J.item() * len(j)
                    stats["kl"] += kl.item() * len(j)
                    stats["n"] += len(j)
            rollouts += 1
            if rollouts % args.eval_every == 0:
                checkpoint(epoch, stats, started)
                stats = dict(ce=0.0, j=0.0, kl=0.0, clipped=0.0, zero_adv=0.0, n=0, states=0)
                started = time.time()
    net.load_state_dict(best_state)
    out.mkdir(parents=True, exist_ok=True)
    rp.save(out / "policy.pt", net, stage=method, layer=data.layer, num_layers=args.num_layers,
            block_size=rp.NUM_ACTIONS, seed=args.seed, cfg=cfg, init=str(init), args=vars(args), val=best["val"],
            best_epoch=best["epoch"], best_rollout=best["rollout"])
    (out / "train.json").write_text(json.dumps(dict(cfg=cfg, init=str(init), args=vars(args), history=history,
                                                    best_epoch=best["epoch"], best_rollout=best["rollout"],
                                                    val=rp.nan_to_none(best["val"])),
                                               indent=1, default=str))
    return best


def cfg_name(cfg):
    if cfg["method"] == "grpo":
        return f"grpo_G{cfg['G']}_lam{cfg['lam']:g}_beta{cfg['beta']:g}"
    if cfg["method"] == "er":
        return f"er_lam{cfg['lam']:g}_beta{cfg['beta']:g}"
    return "cecont"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("ce", "rl"))
    p.add_argument("--data", required=True)
    p.add_argument("--layer", type=int, default=12)
    p.add_argument("--num-layers", type=int, default=36)
    p.add_argument("--no-draft", dest="use_draft", action="store_false")
    p.add_argument("--no-hidden", dest="use_hidden", action="store_false")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--enc-layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--in-dropout", type=float, default=0.0, help="dropout on the normalized hidden state (ce)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=None, help="default: 3e-4 (ce), 1e-4 (rl)")
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--epochs", type=int, default=None, help="default: 30 (ce, early-stopped), 8 (rl)")
    p.add_argument("--patience", type=int, default=3)
    # rl
    p.add_argument("--init")
    p.add_argument("--method", nargs="+", default=["grpo"], choices=("grpo", "er", "ce"))
    p.add_argument("--G", type=int, nargs="+", default=[16])
    p.add_argument("--lam", type=float, nargs="+", default=[1.0])
    p.add_argument("--beta", type=float, nargs="+", default=[0.01])
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--eps-num", type=float, default=1e-4)
    p.add_argument("--rollout", type=int, default=2048, help="states per pi_old snapshot")
    p.add_argument("--inner-epochs", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=8, help="rollouts between val evaluations (best kept)")
    p.add_argument("--rl-dropout", action="store_true", help="dropout on in the second stage's gradient passes")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)
    device = torch.device(args.device)
    if args.lr is None:
        args.lr = 3e-4 if args.stage == "ce" else 1e-4
    if args.epochs is None:
        args.epochs = 30 if args.stage == "ce" else 8
    data = Data(args.data, args.layer, device, use_hidden=args.use_hidden)
    print(f"data: {len(data.R)} blocks, split {[len(v) for v in data.idx.values()]}, layer {args.layer}", flush=True)
    if args.stage == "ce":
        train_ce(data, args, device, args.out)
        return
    if args.init is None:
        raise SystemExit("rl needs --init (a CE checkpoint)")
    init_cfg = torch.load(args.init, map_location="cpu", weights_only=False)["config"]
    args.use_draft, args.use_hidden = init_cfg["use_draft"], init_cfg["use_hidden"]
    cfgs = []
    for method in args.method:
        if method == "grpo":
            cfgs += [dict(method="grpo", G=G, lam=l, beta=b) for G, l, b in itertools.product(args.G, args.lam,
                                                                                             args.beta)]
        elif method == "er":
            cfgs += [dict(method="er", lam=l, beta=b) for l, b in itertools.product(args.lam, args.beta)]
        else:
            cfgs.append(dict(method="ce", lam=0.0, beta=0.0))
    summary = []
    for cfg in cfgs:
        out = args.out / cfg_name(cfg)
        if (out / "policy.pt").exists():
            print(f"skip {out} (done)", flush=True)
            continue
        best = train_rl(data, args.init, cfg, args, device, out)
        summary.append(dict(cfg=cfg, best_epoch=best["epoch"], best_rollout=best["rollout"], val=short(best["val"])))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
