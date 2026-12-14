"""Tables of the system runs of test/run_system.sh: throughput, latency, verify width and work, the policy's
cut outcomes and the greedy-output agreement with full-width DFlash, per batch size.

    python test/system_tables.py <OUT>/<model> --out results/<model>/system

``<OUT>/<model>/b<B>/<mode>/`` (test/run_system.sh) holds one batch_sweep record per mode; ``dflash`` is the reference
of every ratio and of the output comparison (same prompts, same order).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np

ORDER = ("dflash", "dcut", "prefix2", "prefix3", "oracle", "policy-ce", "policy-grpo", "policy-er")
LABEL = {"dflash": "DFlash (full verify)", "dcut": "D-cut auto", "prefix2": "fixed prefix K=2",
         "prefix3": "fixed prefix K=3", "oracle": "oracle K=R (teacher excluded)",
         "policy-ce": "policy CE", "policy-grpo": "policy CE+GRPO", "policy-er": "policy CE+ER"}


def load(mode_dir):
    summary = list(csv.DictReader(open(mode_dir / "summary.csv")))[0]
    rec = json.loads(Path(glob.glob(str(mode_dir / "*" / "s*" / "b*" / "*.json"))[0]).read_text())
    return summary, rec


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def first_divergence(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else n


def row_metrics(summary, rec, base_rec):
    res = rec["results"]
    steps = [s for r in res for s in r.get("steps") or []]
    live_rows = live_tokens = 0
    late = limited = observed = 0
    for s in steps:
        mask = s.get("active_rows") or []
        full = s.get("nominal_verify_width") or 16
        widths = s.get("verify_widths") or [full] * len(mask)
        for live, acc, w in zip(mask, s.get("raw_acceptance") or [], widths):
            if not live or acc is None:
                continue
            w = full if w is None else w
            live_rows += 1
            live_tokens += w
            observed += 1
            if acc + 1 < w:
                late += 1  # the first rejection fell inside the kept prefix: K > R
            elif w < 16:
                limited += 1  # every kept draft accepted under a cut: R >= K (early cut possible)
    lat = np.array([x for r in res for x in r.get("request_latency_s") or []])
    ttft = np.array([x for r in res for x in r.get("ttft_s") or []])
    tpot = np.array([x for r in res for x in r.get("tpot_s") or []])
    ours = [t for r in res for t in r.get("tokens", [])]
    theirs = [t for r in base_rec["results"] for t in r.get("tokens", [])]
    div = [first_divergence(a, b) for a, b in zip(ours, theirs)]
    cut = next((r.get("early_cut") for r in res if r.get("early_cut")), None) or {}
    nsteps = len(steps)
    out = dict(
        status=summary["status"], steps=nsteps, decode_tok_s=num(summary["decode_tok_s"]),
        output_tok_s=num(summary["output_tok_s"]), step_ms=num(summary["step_ms"]),
        committed_per_step=num(summary["committed_per_step"]), tau=num(summary["tau"]),
        live_width=live_tokens / live_rows if live_rows else None,
        work_vs_full=(num(summary.get("token_layer_work_sum")) / num(summary.get("full_width_token_layer_work_sum"))
                      if num(summary.get("full_width_token_layer_work_sum")) else 1.0),
        latency_mean_s=float(lat.mean()) if len(lat) else None, latency_p50_s=float(np.median(lat)) if len(lat) else None,
        latency_p90_s=float(np.percentile(lat, 90)) if len(lat) else None,
        ttft_mean_s=float(ttft.mean()) if len(ttft) else None, tpot_mean_ms=1e3 * float(tpot.mean()) if len(tpot) else None,
        late_fraction=late / observed if observed else None, cut_limited_fraction=limited / observed if observed else None,
        outputs_equal=sum(d is None for d in div), outputs=len(div),
        first_divergence_median=(float(np.median([d for d in div if d is not None]))
                                 if any(d is not None for d in div) else None),
        detector_ms_per_step=(1e3 * cut["decide_s"] / cut["steps"]) if cut.get("steps") else None,
        draft_stats_ms_per_step=(1e3 * cut.get("draft_s", 0) / cut["steps"]) if cut.get("steps") else None)
    return out


def fmt(x, spec):
    return "-" if x is None else format(x, spec)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for bdir in sorted(args.root.glob("b*"), key=lambda d: int(d.name[1:])):
        B = int(bdir.name[1:])
        if not (bdir / "dflash" / "summary.csv").exists():
            continue
        base_summary, base_rec = load(bdir / "dflash")
        base_tok_s = num(base_summary["decode_tok_s"])
        extra = sorted(d.name for d in bdir.iterdir() if d.is_dir() and d.name not in ORDER)  # e.g. policy-grpo-l12
        for mode in (*ORDER, *extra):
            mdir = bdir / mode
            if not (mdir / "summary.csv").exists():
                continue
            summary, rec = load(mdir)
            m = row_metrics(summary, rec, base_rec)
            m.update(B=B, mode=mode, label=LABEL.get(mode, mode),
                     decode_vs_dflash=m["decode_tok_s"] / base_tok_s if m["decode_tok_s"] and base_tok_s else None)
            rows.append(m)
    if not rows:
        raise SystemExit(f"no records under {args.root}")
    keys = list(rows[0].keys())
    with open(args.out / "system.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    lines = [f"{args.root.name}: continuous batching (admit), test requests of the trace capture, context 8k, "
             "output cap 4096, natural EOS, block 16. decode tok/s excludes prefill and graph "
             "captures; the oracle's teacher time is excluded (upper bound). Width = mean verify inputs per live row; "
             "work = token-layer work / full-width DFlash's. K>R = live row-steps whose first rejection fell inside "
             "the kept prefix; cut-limited = row-steps with every kept draft accepted under a cut (R >= K). Outputs = "
             "documents whose greedy output equals full-width DFlash's (bf16 numerics of a packed verify differ; "
             "median first-divergence token index over the rest).", ""]
    for B in sorted({r["B"] for r in rows}):
        lines += [f"### B = {B}", "",
                  "| mode | decode tok/s | vs DFlash | step ms | tokens / step | width | work | latency mean / p90 s "
                  "| TTFT s | TPOT ms | K>R | cut-limited | outputs equal (median div.) | detector ms/step |",
                  "|" + "---|" * 14]
        for r in rows:
            if r["B"] != B:
                continue
            lines.append(
                f"| {r['label']} | {fmt(r['decode_tok_s'], '.1f')} | {fmt(r['decode_vs_dflash'], '.3f')}x | "
                f"{fmt(r['step_ms'], '.1f')} | {fmt(r['committed_per_step'], '.2f')} | {fmt(r['live_width'], '.2f')} | "
                f"{fmt(r['work_vs_full'], '.3f')} | {fmt(r['latency_mean_s'], '.1f')} / {fmt(r['latency_p90_s'], '.1f')} | "
                f"{fmt(r['ttft_mean_s'], '.1f')} | {fmt(r['tpot_mean_ms'], '.1f')} | {fmt(r['late_fraction'], '.1%')} | "
                f"{fmt(r['cut_limited_fraction'], '.1%')} | {r['outputs_equal']}/{r['outputs']} "
                f"({fmt(r['first_divergence_median'], '.0f')}) | {fmt(r['detector_ms_per_step'], '.1f')} |")
        lines.append("")
    (args.out / "system.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
