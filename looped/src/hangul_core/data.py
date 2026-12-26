"""Symbolic sequences and Korean benchmark adapters for HANGUL-CORE v0.

The module reuses only the *data generator* of the Korean color-rewrite
benchmark from ``ecore_lite.korean_task``; it does not load any old model or
checkpoint.  Korean prompts are grounded to operation ids by the external
knowledge layer, so the learned core trains on compact symbolic sequences.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import torch

from .knowledge import KoreanKnowledgePack


@dataclass(frozen=True)
class CoreSequence:
    start_state: int
    operation_ids: tuple[int, ...]
    state_after: tuple[int, ...]  # target after each operation, length = len(operations)

    @property
    def length(self) -> int:
        return len(self.operation_ids)

    @property
    def state_trace(self) -> tuple[int, ...]:
        return (self.start_state,) + self.state_after

    @property
    def answer(self) -> int:
        return self.state_after[-1]


@dataclass
class ColorBenchmark:
    """Frozen natural/compact Korean prompts for evaluation/grounding tests."""

    train: list[Any]
    id_eval: list[Any]
    ood_eval: list[Any]
    style: str
    data_seed: int


def load_color_benchmark(
    *,
    style: str = "compact",
    data_seed: int = 20261226,
    train_per_length: int = 48,
    eval_per_answer: int = 16,
) -> ColorBenchmark:
    """Load the exact color-rewrite splits used by the previous Korean pilot.

    ``style='compact'`` gives the telegraphic Korean prompt used in prior
    end-to-end runs; ``style='natural'`` gives the original full-sentence
    Korean prompts.  Prompts are never tokenized by the modular core; they are
    grounded by :class:`hangul_core.knowledge.KoreanKnowledgePack`.
    """
    if style not in ("compact", "natural"):
        raise ValueError("style must be 'compact' or 'natural'")
    from ecore_lite.korean_pilot import to_compact_example
    from ecore_lite.korean_task import (
        build_pilot_dataset,
        generate_balanced_eval_examples,
    )

    ds = build_pilot_dataset(
        seed=data_seed,
        train_per_length=train_per_length,
        eval_per_answer=eval_per_answer,
        benchmarks=("color_rewrite",),
    )
    natural_id = generate_balanced_eval_examples(
        "color_rewrite",
        lengths=tuple(range(1, 9)),
        per_answer=eval_per_answer,
        seed=int(data_seed) + 1009,
        split="id",
    )
    train = list(ds.train)
    id_eval = list(natural_id)
    ood_eval = list(ds.ood)
    if style == "compact":
        train = [to_compact_example(e) for e in train]
        id_eval = [to_compact_example(e) for e in id_eval]
        ood_eval = [to_compact_example(e) for e in ood_eval]
    return ColorBenchmark(
        train=train,
        id_eval=id_eval,
        ood_eval=ood_eval,
        style=style,
        data_seed=int(data_seed),
    )


def core_sequences_from_examples(
    examples: Sequence[Any],
    knowledge: KoreanKnowledgePack,
) -> list[CoreSequence]:
    """Ground Korean prompts and assert their gold trace matches knowledge."""

    out: list[CoreSequence] = []
    for example in examples:
        parsed = knowledge.parse_color_prompt(example.prompt)
        metadata_start = knowledge.state_id(example.start_state)
        metadata_ops = tuple(knowledge.operation_id(op) for op in example.operations)
        metadata_trace = tuple(knowledge.state_id(s) for s in example.state_trace)
        if parsed.start_state_id != metadata_start:
            raise ValueError(f"start-state mismatch for {example.id}")
        if parsed.operation_ids != metadata_ops:
            raise ValueError(f"operation-parse mismatch for {example.id}")
        if parsed.expected_state_ids != metadata_trace:
            raise ValueError(f"knowledge-rule mismatch with benchmark for {example.id}")
        out.append(
            CoreSequence(
                start_state=parsed.start_state_id,
                operation_ids=parsed.operation_ids,
                state_after=parsed.expected_state_ids[1:],
            )
        )
    return out


def pad_core_sequences(sequences: Sequence[CoreSequence]) -> dict[str, torch.Tensor]:
    """Pad a list of symbolic sequences; active positions are given by lengths."""
    if not sequences:
        raise ValueError("cannot pad an empty sequence list")
    b = len(sequences)
    max_len = max(s.length for s in sequences)
    starts = torch.empty(b, dtype=torch.long)
    ops = torch.zeros((b, max_len), dtype=torch.long)
    targets = torch.zeros((b, max_len), dtype=torch.long)
    lengths = torch.empty(b, dtype=torch.long)
    for row, seq in enumerate(sequences):
        lengths[row] = seq.length
        starts[row] = seq.start_state
        ops[row, : seq.length] = torch.tensor(seq.operation_ids, dtype=torch.long)
        targets[row, : seq.length] = torch.tensor(seq.state_after, dtype=torch.long)
    return {
        "start_state": starts,
        "op_ids": ops,
        "lengths": lengths,
        "targets": targets,
    }


def sample_color_core_batch(
    knowledge: KoreanKnowledgePack,
    batch_size: int,
    min_length: int,
    max_length: int,
    *,
    generator: torch.Generator,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """On-the-fly uniformly random training sequence with exact rule targets."""
    if not (1 <= min_length <= max_length):
        raise ValueError("invalid training length range")
    lengths_cpu = torch.randint(
        int(min_length), int(max_length) + 1, (batch_size,), generator=generator
    )
    lmax = int(lengths_cpu.max().item())
    starts_cpu = torch.randint(
        0, knowledge.n_states, (batch_size,), generator=generator
    )
    ops_cpu = torch.randint(
        0, knowledge.n_operations, (batch_size, lmax), generator=generator
    )
    # transition[state, op] -> next state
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


__all__ = [
    "CoreSequence",
    "ColorBenchmark",
    "load_color_benchmark",
    "core_sequences_from_examples",
    "pad_core_sequences",
    "sample_color_core_batch",
]
