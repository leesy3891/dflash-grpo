"""Seed-paired differences of the main offline comparison (test split), from eval_offline.py's JSON.

    python test/paired_seeds.py results/<name>/offline/offline_test.json   ->   paired_seeds.md next to it

Each policy group holds one checkpoint per seed, every second-stage run starting from the CE checkpoint of its seed;
the difference is taken per seed and summarized by its mean and t = mean / (std / sqrt(n)).
"""
import json
import sys
from pathlib import Path

import numpy as np

PAIRS = (("CE+GRPO", "CE"), ("CE+GRPO", "CE continued (control)"), ("CE+ER", "CE continued (control)"),
         ("CE+GRPO", "CE+ER"), ("CE continued (control)", "CE"))
KEYS = ("reward", "accuracy", "mae", "early_error", "late_error", "nll", "ece")


def main():
    path = Path(sys.argv[1])
    res = json.loads(path.read_text())["results"]
    seeds = {n: {c["seed"]: m for c, m in zip(r["checkpoints"], r["argmax"]["seeds"])}
             for n, r in res.items() if r["kind"] == "policy"}
    n = len(next(iter(seeds.values())))
    lines = [f"Seed-paired differences on the test split (mean over seeds; t = mean / (std / sqrt(n)), n = {n}). "
             "K = argmax pi.", "",
             "| comparison | Δ reward | Δ accuracy | Δ MAE | Δ EarlyError | Δ LateError | Δ NLL | Δ ECE |",
             "|---|---|---|---|---|---|---|---|"]
    for a, b in PAIRS:
        if a not in seeds or b not in seeds:
            continue
        cells = []
        for k in KEYS:
            x = np.array([seeds[a][s][k] - seeds[b][s][k] for s in sorted(seeds[a]) if s in seeds[b]])
            sd = x.std(ddof=1)
            cells.append(f"{x.mean():+.4f} (t={x.mean() / (sd / np.sqrt(len(x))):.1f})" if sd > 0 else f"{x.mean():+.4f}")
        lines.append(f"| {a} − {b} | " + " | ".join(cells) + " |")
    (path.parent / "paired_seeds.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
