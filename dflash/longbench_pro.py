"""Prompts from LongBench Pro (caskcsg/LongBench-Pro), 8k-256k natural documents.

LongBench v1 runs out of real documents past ~16k, so :mod:`dflash.context`
composes longer contexts from same-task passages. LongBench Pro does not need
that: its 1,500 samples are single natural documents in six length buckets
(8k, 16k, 32k, 64k, 128k, 256k, measured by the benchmark with a Qwen
tokenizer), 125 English and 125 Chinese per bucket, across 11 primary tasks.

The prompt is the benchmark's own (``modules/inference.py`` upstream)::

    f"{context}\\n\\n\\n\\n{question}"

as a single user message, with ``question_thinking`` when reasoning is on and
``question_nonthinking`` otherwise. Upstream truncates an over-long prompt by
keeping its first and last halves; here the *context* is middle-truncated
instead, so the question and its answer-format instructions at the end are
never cut. The two coincide whenever the question is shorter than half the
budget, which is every sample at every length this repo runs.

Exact-length fitting follows :func:`dflash.context.build_dataset`'s contract:
every returned prompt is the requested number of templated tokens (within the
same tolerance), and a document too short to reach it is skipped, never padded
or composed. ``bucket="auto"`` draws from the smallest bucket at or above the
target first, so a document is cut as little as possible.

The JSON is one 530 MB file; it is read once per process.
"""

from __future__ import annotations

import functools
import json
import random

from .context import _LENGTH_TOLERANCE, _MAX_FIT_ROUNDS, _truncate_middle

REPO = "caskcsg/LongBench-Pro"
FILE = "longbench_pro.json"
SPLIT = "test"

BUCKETS = {"8k": 8192, "16k": 16384, "32k": 32768, "64k": 65536,
           "128k": 131072, "256k": 262144}
LANGUAGES = ("English", "Chinese")


@functools.lru_cache(maxsize=1)
def _all_rows() -> tuple[dict, ...]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, FILE, repo_type="dataset")
    with open(path, encoding="utf-8") as handle:
        rows = json.load(handle)
    return tuple(rows)


def resolve_buckets(bucket: str, context_length: int) -> list[str]:
    """Buckets to draw from, smallest first.

    ``auto``: every bucket whose nominal length is at least the target -- a
    nominal-8k document may tokenize a little under 8192, so the next bucket
    up is kept as a fallback rather than failing the run.
    """
    if bucket == "auto":
        chosen = [name for name, size in BUCKETS.items() if size >= context_length]
        if not chosen:
            raise ValueError(
                f"LongBench Pro's longest bucket is 256k; nothing reaches {context_length}"
            )
        return chosen
    names = [name.strip() for name in bucket.split(",")]
    unknown = [name for name in names if name not in BUCKETS]
    if unknown:
        raise ValueError(f"unknown LongBench Pro bucket(s) {unknown}; have {list(BUCKETS)}")
    return names


def load_rows(
    *,
    buckets: list[str] | None = None,
    language: str = "English",
    tasks: list[str] | None = None,
) -> list[dict]:
    """Rows filtered by bucket, language ('all' for both) and primary-task prefix.

    ``tasks`` matches the start of ``primary_task`` or ``secondary_task``, so
    ``T3`` or ``T3.1`` both work.
    """
    if language != "all" and language not in LANGUAGES:
        raise ValueError(f"language must be one of {LANGUAGES} or 'all'")
    out = []
    for row in _all_rows():
        if buckets and row["token_length"] not in buckets:
            continue
        if language != "all" and row["language"] != language:
            continue
        if tasks and not any(
            row["primary_task"].startswith(t) or row["secondary_task"].startswith(t)
            for t in tasks
        ):
            continue
        out.append(row)
    return out


def user_message(row: dict, context: str | None = None, *, thinking: bool = False) -> str:
    """The benchmark's prompt, with ``context`` substituted if given."""
    question = row["question_thinking" if thinking else "question_nonthinking"]
    return f"{row['context'] if context is None else context}\n\n\n\n{question}"


def _fit(tokenizer, apply_template, row, context_ids, context_length, thinking):
    """Middle-truncate the context until the templated prompt hits the target."""
    budget = min(context_length, len(context_ids))
    best = None
    for _ in range(_MAX_FIT_ROUNDS):
        context = tokenizer.decode(_truncate_middle(context_ids, budget))
        prompt = apply_template(user_message(row, context, thinking=thinking))
        length = len(tokenizer.encode(prompt, add_special_tokens=False))
        if best is None or abs(length - context_length) < abs(best[1] - context_length):
            best = (prompt, length)
        if length == context_length:
            break
        shortfall = context_length - length
        if budget + shortfall > len(context_ids):
            break
        budget = max(1, budget + shortfall)
    return best


def build_dataset(
    tokenizer,
    apply_template,
    context_length: int,
    num_samples: int,
    *,
    bucket: str = "auto",
    language: str = "English",
    tasks: list[str] | None = None,
    thinking: bool = False,
    seed: int = 42,
    report: dict | None = None,
    ids: list[str] | None = None,
) -> list[dict]:
    """``num_samples`` prompts of exactly ``context_length`` templated tokens.

    Same sample dict as :func:`dflash.context.build_dataset` (``prompt``,
    ``num_input_tokens``, ``task``, ``split``, ``composed``, ``source_index``)
    plus the LongBench Pro metadata a scorer needs (``id``, ``answer``,
    ``bucket``, ``language``, ``difficulty``, ``secondary_task``,
    ``contextual_requirement``). ``composed`` is always False.

    ``ids`` pins the documents (in that order) instead of drawing them, so a
    sweep can cut the same documents to every length.
    """
    names = resolve_buckets(bucket, context_length)
    stats = {
        name: {"documents": 0, "used": 0, "skipped_short": 0, "truncated": 0}
        for name in names
    }
    samples: list[dict] = []
    for name in names:
        rows = load_rows(buckets=[name], language=language, tasks=tasks)
        stats[name]["documents"] = len(rows)
        order = list(range(len(rows)))
        random.Random(seed).shuffle(order)
        if ids is not None:
            position = {row["id"]: i for i, row in enumerate(rows)}
            order = [position[i] for i in ids if i in position]
        for index in order:
            if len(samples) == num_samples:
                break
            row = rows[index]
            context_ids = tokenizer.encode(row["context"], add_special_tokens=False)
            fitted = _fit(tokenizer, apply_template, row, context_ids,
                          context_length, thinking)
            if fitted is None or abs(fitted[1] - context_length) > _LENGTH_TOLERANCE:
                stats[name]["skipped_short"] += 1
                continue
            prompt, length = fitted
            truncated = len(context_ids) > context_length
            stats[name]["used"] += 1
            stats[name]["truncated"] += int(truncated)
            samples.append({
                "prompt": prompt,
                "num_input_tokens": length,
                "task": row["primary_task"],
                "split": f"longbench-pro/{name}",
                "composed": False,
                "source_index": row["id"],
                "id": row["id"],
                "bucket": name,
                "language": row["language"],
                "secondary_task": row["secondary_task"],
                "contextual_requirement": row["contextual_requirement"],
                "difficulty": row["difficulty"],
                "answer": row["answer"],
                "natural_context_tokens": len(context_ids),
                "context_truncated": truncated,
                "thinking_question": thinking,
            })
        if len(samples) == num_samples:
            break

    if report is not None:
        report.clear()
        report.update(stats)
    if len(samples) < num_samples:
        raise ValueError(
            f"Only {len(samples)} of {num_samples} LongBench Pro documents "
            f"({language}, buckets {names}) reached {context_length} tokens: {stats}"
        )
    return samples


def print_report(stats: dict, context_length: int) -> None:
    print(f"\nLongBench Pro feasibility at {context_length} tokens")
    print(f"{'bucket':8s} {'docs':>6s} {'used':>6s} {'truncated':>10s} {'too short':>10s}")
    for name, entry in stats.items():
        print(f"{name:8s} {entry['documents']:6d} {entry['used']:6d} "
              f"{entry['truncated']:10d} {entry['skipped_short']:10d}")
