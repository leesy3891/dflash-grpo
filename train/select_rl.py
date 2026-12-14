"""Pick the second-stage configuration of each method by its best val mean reward (K = argmax pi).

    python train/select_rl.py <rl grid dir>   ->   JSON {grpo: {cfg, dir, val}, er: ..., ce: ...}
"""
import json
import sys
from pathlib import Path

best = {}
for f in sorted(Path(sys.argv[1]).glob("*/train.json")):
    t = json.loads(f.read_text())
    m = t["cfg"]["method"]
    if m not in best or t["val"]["reward"] > best[m]["val"]["reward"]:
        best[m] = dict(cfg=t["cfg"], dir=str(f.parent), val=t["val"], best_epoch=t["best_epoch"],
                       best_rollout=t.get("best_rollout"))
print(json.dumps(best, indent=1))
