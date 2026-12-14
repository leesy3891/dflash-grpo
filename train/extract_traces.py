"""Full-verification traces -> the policy's training set ``{(s, R)}``.

Source: a capture of ``python -m train.collect capture --state-positions all`` (``BatchEngine`` at B = 1, static
scheduler, eager full-width verify, greedy), e.g. train/run_capture.sh. Every captured verify block is ``[x_0 = anchor, x_1 .. x_15 = drafts]`` (D = 15). Target row ``k - 1``
(input ``x_{k-1}``) predicts ``x_k``, so the state that judges draft ``x_k`` is ``h_{k-1}``: the stored positions
``0 .. 14`` of each block are the 15 states ``h_0 .. h_14`` for drafts ``x_1 .. x_15``. The drafter terms of ``x_k``
come from the drafter logits row that proposed it (``draft_*[k - 1]`` in the capture's ``[16]`` arrays).

Label: ``R = tau + 1 in 1 .. 16`` with ``tau`` the engine's accepted drafts (16 = no rejection). Under width ``K`` the
cycle commits ``min(R, K)`` tokens.

Output (``--out``): per layer ``h_l<l>.npy`` (uint16 = raw bf16 bits, [N, 15, H]), ``draft.npy`` (float32 [N, 15, 3]:
log p, entropy, top1 - top2 margin of x_k under the drafter), ``R.npy`` (int8 [N]), ``meta.npz`` (set, request, block,
split per block; 0 train, 1 val, 2 test). Split by prompt: the capture's ``split.json`` test requests are the test split
(the system test set is drawn from them); of the remaining requests ``--val-frac`` per set, by a hash of the id, are val.

    python train/extract_traces.py --record <capture root> --model qwen3-8b --layers 3 --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

SETS = ("lbp8k", "lbp16k", "humaneval", "gpqa")
D = 15
SPLITS = dict(train=0, val=1, test=2)


def val_requests(ids, frac):
    """Deterministic val subset of the non-test requests: the lowest ``frac`` by sha256(id)."""
    ranked = sorted(ids, key=lambda i: hashlib.sha256(f"val:{i}".encode()).hexdigest())
    return set(ranked[: int(round(frac * len(ranked)))])


def load_request(args):
    run_dir, index, layers = args
    blocks = np.load(run_dir / f"blocks_r{index}.npz")
    saved = torch.load(run_dir / f"states_r{index}.pt", map_location="cpu")
    # Pruned captures list their layers; a fresh capture keeps hidden-state layers 0 .. --state-layers in order.
    stored = saved["layers"].tolist() if "layers" in saved else list(range(saved["states"].shape[1]))
    missing = [l for l in layers if l not in stored]
    if missing:
        raise ValueError(f"{run_dir} r{index}: layers {missing} not stored ({stored})")
    lidx = [stored.index(l) for l in layers]
    tau = blocks["tau"].astype(np.int64)
    nb = len(tau)
    block, pos = saved["block"].numpy(), saved["pos"].numpy()
    # Blocks whose 15 judged states h_0 .. h_14 are all stored (every captured block: keep = cls != X).
    have = np.zeros((nb, D), dtype=bool)
    sel = pos < D
    have[block[sel], pos[sel]] = True
    ok = have.all(1) & blocks["has_draft_logits"] & np.isfinite(blocks["draft_logp_d"][:, :D]).all(1)
    rows = np.flatnonzero(ok)
    where = {(int(b), int(p)): i for i, (b, p) in enumerate(zip(block, pos))}
    take = np.array([[where[(int(b), p)] for p in range(D)] for b in rows], dtype=np.int64).reshape(-1, D)
    states = saved["states"]  # [n, k, H] bf16
    h = {l: states[torch.from_numpy(take.reshape(-1)), li].view(len(rows), D, -1).view(torch.int16).numpy()
         .view(np.uint16) for l, li in zip(layers, lidx)}
    draft = np.stack([blocks[k][rows, :D] for k in ("draft_logp_d", "draft_entropy", "draft_margin")], -1)
    # Alignment check: x_k = block_ids[:, k] is the draft judged by h_{k-1}; the capture's d[:, k-1] is the same token.
    assert (blocks["block_ids"][rows, 1:] == blocks["d"][rows, :D]).all()
    return dict(h=h, draft=draft.astype(np.float32), R=(tau[rows] + 1).astype(np.int8), block=rows.astype(np.int32),
                dropped=int(nb - len(rows)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--record", required=True, type=Path)
    p.add_argument("--model", default="qwen3-8b")
    p.add_argument("--layers", type=int, nargs="+", default=[12])
    p.add_argument("--sets", nargs="+", default=list(SETS))
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    jobs, info = [], []
    for si, s in enumerate(args.sets):
        split = json.loads((args.record / s / "split.json").read_text())
        run_dir = args.record / s / args.model
        test = set(split["test"])
        reqs = []
        for f in sorted(run_dir.glob("request_r*.json"), key=lambda f: int(f.stem.split("_r")[1])):
            r = json.loads(f.read_text())
            reqs.append((int(f.stem.split("_r")[1]), r["id"]))
        val = val_requests([rid for _, rid in reqs if rid not in test], args.val_frac)
        for index, rid in reqs:
            sp = "test" if rid in test else "val" if rid in val else "train"
            jobs.append((run_dir, index, args.layers))
            info.append((si, s, index, rid, SPLITS[sp]))
    print(f"{len(jobs)} requests", flush=True)

    hs = {l: [] for l in args.layers}
    draft, R, meta = [], [], dict(set=[], request=[], block=[], split=[])
    requests = []
    dropped = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for n, ((si, s, index, rid, sp), out) in enumerate(zip(info, pool.map(load_request, jobs, chunksize=1))):
            for l in args.layers:
                hs[l].append(out["h"][l])
            draft.append(out["draft"])
            R.append(out["R"])
            nb = len(out["R"])
            meta["set"].append(np.full(nb, si, np.int8))
            meta["request"].append(np.full(nb, len(requests), np.int32))
            meta["block"].append(out["block"])
            meta["split"].append(np.full(nb, sp, np.int8))
            requests.append(dict(set=s, index=index, id=rid, split=sp, blocks=nb))
            dropped += out["dropped"]
            if n % 50 == 0:
                print(f"{n}/{len(jobs)} {s} r{index}: {nb} blocks", flush=True)

    for l in args.layers:
        np.save(args.out / f"h_l{l}.npy", np.concatenate(hs[l]))
        hs[l] = None
    np.save(args.out / "draft.npy", np.concatenate(draft))
    R = np.concatenate(R)
    np.save(args.out / "R.npy", R)
    meta = {k: np.concatenate(v) for k, v in meta.items()}
    np.savez(args.out / "meta.npz", **meta)
    counts = {sp: int((meta["split"] == c).sum()) for sp, c in SPLITS.items()}
    req_counts = {sp: sum(r["split"] == c for r in requests) for sp, c in SPLITS.items()}
    summary = dict(record=str(args.record), model=args.model, layers=args.layers, sets=args.sets, D=D,
                   val_frac=args.val_frac, blocks=int(len(R)), blocks_by_split=counts, requests_by_split=req_counts,
                   dropped_blocks=dropped, R_hist=np.bincount(R, minlength=17)[1:].tolist(),
                   alignment="h[:, k-1] judges draft x_k (k = 1..15); R = tau + 1 (16 = no rejection)",
                   command=sys.argv)
    (args.out / "requests.json").write_text(json.dumps(requests, indent=1))
    (args.out / "dataset.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
