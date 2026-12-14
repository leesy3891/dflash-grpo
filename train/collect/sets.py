"""Freeze the prompts of one evaluation set for every model, plus its request-level train/test split (CPU).

Sets (reasoning on, the target's own chat template):
  lbp8k, lbp16k  LongBench Pro, English, the 8k / 16k bucket, every document; the context is middle-truncated to
                 the set length (a document that tokenizes shorter is kept whole, ``shorter_than_requested``)
  humaneval      openai/openai_humaneval test (164), dflash.benchmark's prompt
  gpqa           Idavidrein/gpqa gpqa_diamond (198, gated: needs an HF login); the four choices are shuffled per
                 question with a fixed seed

Only documents that every model's tokenizer can render are kept, so the models share request ids.
Writes <out>/<model>/prompts.json ({"rows": [...]}) and <out>/split.json (test = 20% of the ids, drawn per task
stratum with a fixed seed).

    python -m train.collect sets --set humaneval --out work/capture/humaneval
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

MODELS_DEFAULT = ("qwen3-8b", "qwen3.5-9b", "qwen3.5-35b-a3b", "gemma-4-26b-a4b")
SETS = ("lbp8k", "lbp16k", "humaneval", "gpqa")
GPQA_SUFFIX = ("Please reason step by step, and put your final answer (the letter A, B, C or D) "
               "within \\boxed{}.")


def _row(id_, task, ids, **extra):
    return dict(id=id_, task=task, input_ids=ids, actual_tokens=len(ids),
                token_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(), **extra)


def _documents(name: str, seed: int) -> list[dict]:
    """[{id, task, content | lbp}] in a fixed order."""
    if name.startswith("lbp"):
        from dflash import longbench_pro
        bucket = {"lbp8k": "8k", "lbp16k": "16k"}[name]
        rows = sorted(longbench_pro.load_rows(buckets=[bucket], language="English"), key=lambda r: r["id"])
        return [dict(id=r["id"], task=r["primary_task"], lbp=r) for r in rows]
    import datasets
    if name == "humaneval":
        from dflash.benchmark import DATASETS
        fmt = DATASETS["humaneval"]["format"]
        data = datasets.load_dataset("openai/openai_humaneval", split="test")
        return [dict(id=x["task_id"], task="humaneval", content=fmt(x)) for x in data]
    if name == "gpqa":
        data = datasets.load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
        out = []
        for x in data:
            choices = [x["Correct Answer"], x["Incorrect Answer 1"], x["Incorrect Answer 2"], x["Incorrect Answer 3"]]
            choices = [c.strip() for c in choices]
            rng = random.Random(f"{seed}:{x['Record ID']}")
            order = list(range(4))
            rng.shuffle(order)
            letters = "ABCD"
            body = "\n".join(f"{letters[i]}) {choices[k]}" for i, k in enumerate(order))
            content = f"{x['Question'].strip()}\n\n{body}\n\n{GPQA_SUFFIX}"
            out.append(dict(id=x["Record ID"], task=x.get("High-level domain") or "gpqa", content=content,
                            answer=letters[order.index(0)]))
        return out
    raise ValueError(f"unknown set {name!r}; have {SETS}")


def freeze(name: str, out: Path, models=MODELS_DEFAULT, seed: int = 42, test_frac: float = 0.2,
           reasoning: str = "on") -> dict:
    from transformers import AutoTokenizer
    from dflash.arch import models as arch_models, prompts
    from dflash import longbench_pro
    from dflash.context import _LENGTH_TOLERANCE

    length = {"lbp8k": 8192, "lbp16k": 16384}.get(name)
    tokenizers = {m: AutoTokenizer.from_pretrained(arch_models.resolve(m).target) for m in models}
    render = {m: prompts._reasoning_template(t, reasoning)[0] for m, t in tokenizers.items()}
    rows = {m: [] for m in models}
    dropped = []
    for doc in _documents(name, seed):
        got = {}
        for m, tok in tokenizers.items():
            if length:
                fitted = longbench_pro._fit(tok, render[m], doc["lbp"], tok.encode(doc["lbp"]["context"],
                                            add_special_tokens=False), length, reasoning == "on")
                if fitted is None:
                    break
                ids = tok.encode(fitted[0], add_special_tokens=False)
                short = length - len(ids) > _LENGTH_TOLERANCE
                if len(ids) - length > _LENGTH_TOLERANCE:
                    break
                got[m] = _row(doc["id"], doc["task"], ids, shorter_than_requested=short)
            else:
                ids = tok.encode(render[m](doc["content"]), add_special_tokens=False)
                extra = {"answer": doc["answer"]} if "answer" in doc else {}
                got[m] = _row(doc["id"], doc["task"], ids, **extra)
        if len(got) == len(models):
            for m in models:
                rows[m].append(got[m])
        else:
            dropped.append(doc["id"])
    ids = [r["id"] for r in rows[models[0]]]
    tasks = {r["id"]: r["task"] for r in rows[models[0]]}
    rng = random.Random(seed)
    test = []
    for task in sorted(set(tasks.values())):
        members = sorted(i for i in ids if tasks[i] == task)
        rng.shuffle(members)
        test += members[:round(test_frac * len(members))]
    split = dict(set=name, seed=seed, test_frac=test_frac, n=len(ids), test=sorted(test),
                 train=sorted(set(ids) - set(test)), dropped=dropped)
    out.mkdir(parents=True, exist_ok=True)
    for m in models:
        (out / m).mkdir(exist_ok=True)
        (out / m / "prompts.json").write_text(json.dumps(dict(set=name, model=m, reasoning=reasoning,
                                                              rows=rows[m])))
    (out / "split.json").write_text(json.dumps(split, indent=1))
    lens = [r["actual_tokens"] for r in rows[models[0]]]
    print(f"{name}: {len(ids)} prompts ({len(dropped)} dropped), test {len(split['test'])} / train "
          f"{len(split['train'])}, {models[0]} tokens {min(lens)}..{max(lens)}")
    return split


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m train.collect sets")
    p.add_argument("--set", required=True, choices=SETS)
    p.add_argument("--out", required=True)
    p.add_argument("--models", default=",".join(MODELS_DEFAULT))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-frac", type=float, default=0.2)
    args = p.parse_args(argv)
    freeze(args.set, Path(args.out), tuple(args.models.split(",")), args.seed, args.test_frac)
    return 0
