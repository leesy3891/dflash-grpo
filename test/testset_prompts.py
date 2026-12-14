"""The probe's held-out test requests of every multiset set, as the sweep's frozen prompt file.

The trace capture (train/run_capture.sh, from `python -m train.collect sets`) froze each set's prompts per model
(<set>/<model>/prompts.json, reasoning on, the target's chat template) and split requests 80/20 by request
(<set>/split.json). The test rows of lbp8k, lbp16k, humaneval and gpqa are taken with their token ids as captured
and interleaved in one fixed order (seed 0); the file is written as <record_dir>/<model>/prompts_s8192.json for
each given record directory, which the sweep then uses as is (--resume).

  python testset_prompts.py <capture root> <model> <record_dir> [<record_dir> ...]
  TESTSET_SPLIT=train takes the train split instead (the probe's own training requests).
  TESTSET_SETS=lbp8k,humaneval,gpqa limits the sets (lbp16k does not fit B = 32: the drafter's buffers are
  [B, longest prompt, ...], over one 48 GB card at 16k).
  TESTSET_REPEAT=k appends k - 1 more passes over the same requests, each shuffled again (seed = pass index) and
  its ids suffixed "#<pass>" (unique ids per row): more row-steps of the same test set at a larger B.
"""
import hashlib
import json
import os
import random
import sys
from pathlib import Path

SETS = tuple(os.environ.get("TESTSET_SETS", "lbp8k,lbp16k,humaneval,gpqa").split(","))


def rows_for(root, model):
    out = []
    for s in SETS:
        test = set(json.loads((root / s / "split.json").read_text())[os.environ.get("TESTSET_SPLIT", "test")])
        for row in json.loads((root / s / model / "prompts.json").read_text())["rows"]:
            if row["id"] in test:
                ids = row["input_ids"]
                if hashlib.sha256(json.dumps(ids).encode()).hexdigest() != row["token_sha256"]:
                    raise ValueError(f"{s} {row['id']}: token hash mismatch")
                out.append(dict(row, id=f"{s}:{row['id']}", set=s, bucket=s))
    random.Random(0).shuffle(out)
    return out


def main():
    root, model = Path(sys.argv[1]), sys.argv[2]
    rows = rows_for(root, model)
    base = list(rows)
    for k in range(2, int(os.environ.get("TESTSET_REPEAT", "1")) + 1):
        again = [dict(r, id=f"{r['id']}#{k}") for r in base]
        random.Random(k - 1).shuffle(again)
        rows += again
    counts = {s: sum(r["set"] == s for r in rows) for s in SETS}
    for record_dir in sys.argv[3:]:
        path = Path(record_dir) / model / "prompts_s8192.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(model=model, requested_tokens=8192, rows=rows,
                                        source=f"{root} test splits {counts}")))
    print(model, len(rows), counts, "max prompt", max(r["actual_tokens"] for r in rows))


if __name__ == "__main__":
    main()
