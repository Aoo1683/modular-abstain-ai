"""Synthetic Korean conditional-branch state-machine benchmark (color_branch).

States are (colour, door open/closed), six total.  Operations are permutations
whose semantics depend on the door bit; the task therefore requires carrying
both the colour and the condition bit across steps.
"""
from __future__ import annotations

import random
from typing import Any

from ecore_lite.korean_task import KoreanTaskExample

from .data import ColorBenchmark
from .knowledge import KoreanKnowledgePack


def _make_example(
    knowledge: KoreanKnowledgePack,
    *,
    start: int,
    ops: tuple[int, ...],
    seed: int,
    index: int,
    split: str,
    style: str,
) -> KoreanTaskExample:
    trace_ids = knowledge.apply_sequence(start, ops)
    trace = tuple(knowledge.state_name(i) for i in trace_ids)
    operations = tuple(knowledge.operation_names[op] for op in ops)
    if style == "compact":
        prompt = (
            f"시작: {trace[0]}\n"
            f"규칙: {', '.join(operations)}\n"
            "마지막 상태는?\n"
        )
    elif style == "natural":
        prompt = (
            f"시작 상태는 {trace[0]}이야.\n"
            "아래 규칙을 순서대로 적용해.\n"
            + "\n".join(op + "." for op in operations)
            + "\n마지막 상태는 뭐야?\n"
        )
    else:
        raise ValueError(f"unknown style {style!r}")
    surface = knowledge.surface
    thought = surface.arrow.join(trace)
    answer = trace[-1]
    completion = (
        f"{surface.thought_open}{thought}{surface.thought_close}"
        f"{surface.answer_open}{answer}{surface.answer_close}"
    )
    return KoreanTaskExample(
        id=f"{split}/color_branch/{style}/L{len(ops):02d}/{index:03d}",
        benchmark="color_branch",
        split=split,
        length=len(ops),
        prompt=prompt,
        completion=completion,
        text=prompt + completion,
        thought=thought,
        answer=answer,
        start_state=trace[0],
        state_trace=trace,
        operations=operations,
        query=None,
        word_spans=(),
        morpheme_spans=(),
    )


def _generate_split(
    knowledge: KoreanKnowledgePack,
    lengths: tuple[int, ...],
    per_length: int,
    *,
    seed: int,
    split: str,
    style: str,
) -> list[KoreanTaskExample]:
    rng = random.Random(seed)
    examples: list[KoreanTaskExample] = []
    for length in lengths:
        for index in range(per_length):
            start = rng.randrange(knowledge.n_states)
            ops = tuple(rng.randrange(knowledge.n_operations) for _ in range(length))
            examples.append(
                _make_example(
                    knowledge, start=start, ops=ops, seed=seed, index=index,
                    split=split, style=style,
                )
            )
    return examples


def load_branch_benchmark(
    *,
    style: str = "compact",
    data_seed: int = 20261226,
    train_per_length: int = 48,
    eval_per_answer: int = 16,
) -> ColorBenchmark:
    """Generate deterministic branch-task examples (compatible with trainer API).

    ``train_per_length`` and ``eval_per_answer`` are accepted for compatibility
    with the trainer's benchmark loader signature.  ID has eight lengths ×64
    examples, OOD has lengths 9/10/12/16 ×128; training has 1..8 ×64 per
    style unless ``train_per_length`` explicitly overrides.
    """
    from .knowledge import load_knowledge

    knowledge = load_knowledge("knowledge/ko_branch_v1.json")
    train_count = int(train_per_length) if train_per_length != 48 else 64
    train = _generate_split(
        knowledge, tuple(range(1, 9)), train_count,
        seed=data_seed + 11, split="train", style=style,
    )
    id_eval = _generate_split(
        knowledge, tuple(range(1, 9)), 64,
        seed=data_seed + 1011, split="id", style=style,
    )
    ood_eval = _generate_split(
        knowledge, (9, 10, 12, 16), 128,
        seed=data_seed + 2011, split="ood", style=style,
    )
    return ColorBenchmark(
        train=train, id_eval=id_eval, ood_eval=ood_eval,
        style=style, data_seed=int(data_seed),
    )


__all__ = ["load_branch_benchmark"]
