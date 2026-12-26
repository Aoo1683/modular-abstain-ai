"""Synthetic Korean bracket-depth working-memory task (`bracket_depth`).

Depth states 0..24 and an absorbing error state 25.  Opening pushes +1 and
closing pops -1; closing at 0 or opening above 24 enters the error state.
"""
from __future__ import annotations

import random

import torch
from ecore_lite.korean_task import KoreanTaskExample

from .data import ColorBenchmark
from .knowledge import KoreanKnowledgePack, load_knowledge


MAX_START_DEPTH = 8


def _make_example(
    knowledge: KoreanKnowledgePack,
    *,
    start: int,
    ops: tuple[int, ...],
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
            "마지막 깊이는?\n"
        )
    elif style == "natural":
        prompt = (
            f"시작 깊이는 {trace[0]}이야.\n"
            "아래 규칙을 순서대로 적용해.\n"
            + "\n".join(op + "." for op in operations)
            + "\n마지막 깊이는 뭐야?\n"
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
        id=f"{split}/bracket_depth/{style}/L{len(ops):02d}/{index:03d}",
        benchmark="bracket_depth",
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
    out = []
    for length in lengths:
        for index in range(per_length):
            start = rng.randrange(0, MAX_START_DEPTH + 1)
            ops = tuple(rng.randrange(knowledge.n_operations) for _ in range(length))
            out.append(
                _make_example(
                    knowledge, start=start, ops=ops, index=index, split=split, style=style
                )
            )
    return out


def load_bracket_benchmark(
    *,
    style: str = "compact",
    data_seed: int = 20261226,
    train_per_length: int = 48,
    eval_per_answer: int = 16,
) -> ColorBenchmark:
    knowledge = load_knowledge("knowledge/ko_bracket_v1.json")
    train_count = int(train_per_length) if train_per_length != 48 else 64
    train = _generate_split(
        knowledge, tuple(range(1, 9)), train_count,
        seed=data_seed + 31, split="train", style=style,
    )
    id_eval = _generate_split(
        knowledge, tuple(range(1, 9)), 64,
        seed=data_seed + 1031, split="id", style=style,
    )
    ood_eval = _generate_split(
        knowledge, (9, 10, 12, 16, 24), 128,
        seed=data_seed + 2031, split="ood", style=style,
    )
    return ColorBenchmark(
        train=train, id_eval=id_eval, ood_eval=ood_eval,
        style=style, data_seed=int(data_seed),
    )


def sample_bracket_core_batch(
    knowledge: KoreanKnowledgePack,
    batch_size: int,
    min_length: int,
    max_length: int,
    *,
    generator: torch.Generator,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    lengths_cpu = torch.randint(
        int(min_length), int(max_length) + 1, (batch_size,), generator=generator
    )
    lmax = int(lengths_cpu.max().item())
    starts_cpu = torch.randint(
        0, MAX_START_DEPTH + 1, (batch_size,), generator=generator
    )
    ops_cpu = torch.randint(
        0, knowledge.n_operations, (batch_size, lmax), generator=generator
    )
    trans = torch.tensor(
        [
            [knowledge.operations[op].transition[state] for op in range(knowledge.n_operations)]
            for state in range(knowledge.n_states)
        ],
        dtype=torch.long,
    )
    state = starts_cpu.clone()
    target_rows = []
    for step in range(lmax):
        active = lengths_cpu > step
        next_state = trans[state, ops_cpu[:, step]]
        state = torch.where(active, next_state, state)
        target_rows.append(state.clone())
    targets_cpu = torch.stack(target_rows, dim=1)
    return {
        "start_state": starts_cpu.to(device),
        "op_ids": ops_cpu.to(device),
        "lengths": lengths_cpu.to(device),
        "targets": targets_cpu.to(device),
    }


__all__ = ["load_bracket_benchmark", "sample_bracket_core_batch", "MAX_START_DEPTH"]
