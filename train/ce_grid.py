"""Validation grid of the CE stage (architecture / regularization), one process, the features loaded once.

    python train/ce_grid.py --data <dataset dir> --layer 12 --out <dir> --shard 0/4 \
        --d-model 128 256 --dropout 0.1 0.3 --in-dropout 0 0.2 0.5 --wd 0.05 0.5 --lr 3e-4 1e-4

Each configuration is trained by ``train_policy.train_ce`` into ``<out>/<name>``; ``--shard i/n`` takes every n-th.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_policy as tp  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--layer", type=int, default=12)
    p.add_argument("--num-layers", type=int, default=36, help="the target's decoder layers L")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--seed", type=int, default=0)
    grid = dict(d_model=[256], enc_layers=[2], dropout=[0.1], in_dropout=[0.0], wd=[0.05], lr=[3e-4])
    for name, default in grid.items():
        kind = int if name in ("d_model", "enc_layers") else float
        p.add_argument("--" + name.replace("_", "-"), type=kind, nargs="+", default=default)
    args = p.parse_args()
    i, n = (int(x) for x in args.shard.split("/"))
    cfgs = [dict(zip(grid, v)) for v in itertools.product(*(getattr(args, k) for k in grid))][i::n]
    data = tp.Data(args.data, args.layer, torch.device("cuda"))
    for cfg in cfgs:
        name = "_".join(f"{k}{v:g}" for k, v in cfg.items())
        out = args.out / name
        if (out / "policy.pt").exists():
            continue
        targs = argparse.Namespace(heads=4, use_draft=True, use_hidden=True, seed=args.seed, batch=512, epochs=40,
                                   patience=4, num_layers=args.num_layers, layer=args.layer, data=args.data, **cfg)
        best = tp.train_ce(data, targs, torch.device("cuda"), out)
        print(json.dumps(dict(cfg=cfg, val=tp.short(best))), flush=True)


if __name__ == "__main__":
    main()
