"""Validation tables of the CE grid and the second-stage grid (the selection record).

    python train/grid_tables.py <runs root> --out results/<name>/selection
"""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ce = []
    for f in sorted((args.runs / "ce_grid").glob("*/train.json")):
        t = json.loads(f.read_text())
        a = t["args"]
        ce.append(dict(d_model=a["d_model"], dropout=a["dropout"], in_dropout=a.get("in_dropout", 0.0), wd=a["wd"],
                       lr=a["lr"], epochs=len(t["history"]), **{k: t["val"][k] for k in ("nll", "reward", "accuracy",
                                                                                          "mae")}))
    ce.sort(key=lambda r: r["nll"])
    lines = ["CE grid (seed 0), val split, sorted by val NLL (the selection criterion; K = argmax pi for reward).", "",
             "| d_model | dropout | input dropout | wd | lr | epochs | val NLL | val reward | val acc | val MAE |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['d_model']} | {r['dropout']:g} | {r['in_dropout']:g} | {r['wd']:g} | {r['lr']:g} | {r['epochs']} | "
              f"{r['nll']:.4f} | {r['reward']:.4f} | {r['accuracy']:.4f} | {r['mae']:.4f} |" for r in ce]
    (args.out / "ce_grid.md").write_text("\n".join(lines) + "\n")
    rl = []
    for f in sorted((args.runs / "rl_grid" / "s0").glob("*/train.json")):
        t = json.loads(f.read_text())
        c = t["cfg"]
        rl.append(dict(name=f.parent.name, method=c["method"], G=c.get("G"), lam=c["lam"], beta=c["beta"],
                       epoch=t["best_epoch"], rollout=t.get("best_rollout"),
                       **{k: t["val"][k] for k in ("reward", "accuracy", "mae", "nll", "ece", "mean_K")}))
    rl.sort(key=lambda r: -r["reward"])
    start = json.loads(next((args.runs / "rl_grid" / "s0").glob("*/train.json")).read_text())["history"][0]["val"]
    lines = [f"Second stage from CE seed 0 (val reward {start['reward']:.4f}, NLL {start['nll']:.4f}), lr 1e-5, dropout "
             "off, 6 epochs, val every 4 rollouts of 2048 states; best val reward kept. Sorted by val reward.", "",
             "| method | G | lambda_RL | beta | best at (epoch, rollout) | val reward | acc | MAE | NLL | ECE | mean K |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['method']} | {r['G'] or '-'} | {r['lam']:g} | {r['beta']:g} | ({r['epoch']}, {r['rollout']}) | "
              f"{r['reward']:.4f} | {r['accuracy']:.4f} | {r['mae']:.4f} | {r['nll']:.4f} | {r['ece']:.4f} | "
              f"{r['mean_K']:.2f} |" for r in rl]
    (args.out / "rl_grid.md").write_text("\n".join(lines) + "\n")
    print(f"{len(ce)} CE configurations, {len(rl)} second-stage configurations -> {args.out}")


if __name__ == "__main__":
    main()
