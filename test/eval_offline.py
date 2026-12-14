"""Prediction metrics of trained policies on the held-out test requests (no target runs).

Groups of checkpoints (``NAME=GLOB``, one checkpoint per seed) are scored on the test split of the dataset of
``train/extract_traces.py``; each metric is reported as the mean and the sample std over the group's seeds. Decisions:
``argmax`` (``K = R_hat``, the runtime rule) and ``bayes`` (the action of the highest expected reward under the
policy's own distribution, a decoding-only control). Reference rows: the best constant ``K`` chosen on the val split
by the same reward (fixed prefix), full verification (``K = 16``) and the oracle ``K = R``.

    python test/eval_offline.py --data <dataset dir> --group CE='<runs>/final/s*/ce/policy.pt' \
        --group CE+GRPO='<runs>/final/s*/grpo/policy.pt' --out results/<name>/offline
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dflash import rejection_policy as rp  # noqa: E402

SPLITS = dict(train=0, val=1, test=2)
SUMMARY = ("reward", "accuracy", "mae", "early_error", "late_error", "mean_K", "nll", "ece", "expected_reward")


class SplitData:
    def __init__(self, root, split, device):
        self.root = Path(root)
        sp = np.load(self.root / "meta.npz")["split"]
        self.rows = np.flatnonzero(sp == SPLITS[split])
        self.R = torch.from_numpy(np.load(self.root / "R.npy")[self.rows].astype(np.int64)).to(device)
        self.draft = torch.from_numpy(np.load(self.root / "draft.npy")[self.rows]).to(device)
        self.meta = json.loads((self.root / "dataset.json").read_text())
        self.device = device
        self.h = {}

    def hidden(self, layer):
        if layer not in self.h:
            raw = np.load(self.root / f"h_l{layer}.npy", mmap_mode="r")
            x = np.ascontiguousarray(raw[self.rows]).view(np.int16)
            self.h[layer] = torch.from_numpy(x).to(self.device).view(torch.bfloat16)
        return self.h[layer]


@torch.no_grad()
def logprobs(net, data, layer, bs=4096):
    out = []
    h = data.hidden(layer) if net.use_hidden else None
    for a in range(0, len(data.R), bs):
        out.append(torch.log_softmax(net(None if h is None else h[a:a + bs], data.draft[a:a + bs]), -1))
    return torch.cat(out)


def aggregate(runs):
    """Mean / std over seeds of the scalar metrics, the per-class recall and the proxy."""
    def flat(m):
        out = {k: m[k] for k in SUMMARY if k in m and m[k] is not None}
        out.update({f"recall_{r}": v for r, v in m["recall"].items() if v is not None})
        out.update({f"proxy_{k}": v for k, v in m.get("proxy", {}).items()})
        nr = m["no_rejection"]
        out.update(no_rejection_recall=nr["recall"], no_rejection_precision=nr["precision"])
        return out
    rows = [flat(m) for m in runs]
    keys = [k for k in rows[0] if all(r.get(k) is not None for r in rows)]
    return {k: dict(mean=float(np.mean([r[k] for r in rows])),
                    std=float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0) for k in keys}


def fmt(cell, digits=3):
    if cell is None:
        return "-"
    if isinstance(cell, dict):
        return f"{cell['mean']:.{digits}f} ± {cell['std']:.{digits}f}" if cell["std"] else f"{cell['mean']:.{digits}f}"
    return f"{cell:.{digits}f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--group", action="append", default=[], help="NAME=GLOB of policy.pt files (one per seed)")
    p.add_argument("--num-layers", type=int, default=36)
    p.add_argument("--split", default="test")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    device = torch.device(args.device)
    data = SplitData(args.data, args.split, device)
    val = SplitData(args.data, "val", device)
    R = data.R
    L = args.num_layers
    results, tables = {}, []

    # Reference decisions. The fixed prefix: the constant K of the best val reward (no features).
    best_k = max(range(1, rp.NUM_ACTIONS + 1), key=lambda k: rp.reward(torch.tensor(k, device=device), val.R).mean())
    groups = [g.split("=", 1) for g in args.group]
    layers = sorted({int(torch.load(f, map_location="cpu", weights_only=False)["layer"])
                     for _, pat in groups for f in glob.glob(pat)}) or [12]
    for layer in layers:
        refs = {f"fixed prefix K={best_k}": torch.full_like(R, best_k), "full verify (K=16)": torch.full_like(R, 16),
                "oracle K=R": R}
        for name, K in refs.items():
            results[f"{name} @l{layer}"] = dict(kind="reference", layer=layer, argmax=rp.metrics(
                R, K, num_layers=L, layer=layer))

    for name, pat in groups:
        files = sorted(glob.glob(pat))
        if not files:
            raise SystemExit(f"{name}: no checkpoint matches {pat}")
        per = dict(argmax=[], bayes=[])
        info = []
        for f in files:
            net, ckpt = rp.load(f, device)
            logp = logprobs(net, data, int(ckpt["layer"]))
            for rule in per:
                per[rule].append(rp.metrics(R, rp.decide(logp, rule), logp=logp, num_layers=L, layer=int(ckpt["layer"])))
            info.append(dict(path=f, layer=int(ckpt["layer"]), stage=ckpt.get("stage"), cfg=ckpt.get("cfg"),
                             seed=ckpt.get("seed"), config=ckpt["config"]))
        results[name] = dict(kind="policy", checkpoints=info, layer=info[0]["layer"],
                             **{rule: dict(seeds=[rp.nan_to_none(m) for m in ms], agg=aggregate(ms))
                                for rule, ms in per.items()})

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"offline_{args.split}.json").write_text(json.dumps(dict(
        data=str(args.data), split=args.split, n=int(len(R)), best_constant_K=best_k, num_layers=L,
        results=results), indent=1))

    head = ("| policy | seeds | reward | accuracy | MAE | EarlyError | LateError | mean K | NLL | ECE |"
            " tokens / k token-layers |")
    lines = [f"Test split: {len(R)} blocks of {args.split} requests; R = first rejected position (16 = none); "
             f"u = 2^-|K - R|; proxy cost (D+1) l + K (L - l), L = {L}. Mean ± std over seeds.", "",
             "### K = argmax policy (runtime rule)", "", head, "|" + "---|" * 11]
    for name, r in results.items():
        if r["kind"] == "reference":
            m = r["argmax"]
            lines.append(f"| {name} | - | {fmt(m['reward'])} | {fmt(m['accuracy'])} | {fmt(m['mae'])} | "
                         f"{fmt(m['early_error'])} | {fmt(m['late_error'])} | {fmt(m['mean_K'], 2)} | - | - | "
                         f"{fmt(m['proxy']['progress_per_ktl'], 2)} |")
            continue
        a = r["argmax"]["agg"]
        lines.append(f"| {name} | {len(r['checkpoints'])} | {fmt(a['reward'])} | {fmt(a['accuracy'])} | "
                     f"{fmt(a['mae'])} | {fmt(a['early_error'])} | {fmt(a['late_error'])} | {fmt(a['mean_K'], 2)} | "
                     f"{fmt(a.get('nll'))} | {fmt(a.get('ece'))} | {fmt(a['proxy_progress_per_ktl'], 2)} |")
    lines += ["", "### K = argmax expected reward under the policy (decoding control)", "", head, "|" + "---|" * 11]
    for name, r in results.items():
        if r["kind"] != "policy":
            continue
        a = r["bayes"]["agg"]
        lines.append(f"| {name} | {len(r['checkpoints'])} | {fmt(a['reward'])} | {fmt(a['accuracy'])} | "
                     f"{fmt(a['mae'])} | {fmt(a['early_error'])} | {fmt(a['late_error'])} | {fmt(a['mean_K'], 2)} | "
                     f"{fmt(a.get('nll'))} | {fmt(a.get('ece'))} | {fmt(a['proxy_progress_per_ktl'], 2)} |")
    support = torch.bincount(R, minlength=rp.NUM_ACTIONS + 1)[1:].tolist()
    lines += ["", "### Per-class recall (argmax), mean over seeds", "",
              "| policy | " + " | ".join(f"R={r}" for r in range(1, 17)) + " | no-rej. precision |",
              "|" + "---|" * 18, "| support | " + " | ".join(str(s) for s in support) + " | - |"]
    for name, r in results.items():
        if r["kind"] != "policy":
            continue
        a = r["argmax"]["agg"]
        cells = [f"{a[f'recall_{k}']['mean']:.2f}" if f"recall_{k}" in a else "-" for k in range(1, 17)]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {fmt(a.get('no_rejection_precision'), 2)} |")
    (args.out / f"offline_{args.split}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
