"""Korean box_move benchmark adapter, symbolic batches, and system evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Any, Sequence

import torch

from .box_task import BoxKnowledgePack
from .data import CoreSequence


@dataclass
class BoxBenchmark:
    train: list[Any]
    id_eval: list[Any]
    ood_eval: list[Any]
    style: str
    data_seed: int


def load_box_benchmark(
    *,
    style: str = "compact",
    data_seed: int = 20261226,
    train_per_length: int = 48,
    eval_per_answer: int = 16,
) -> BoxBenchmark:
    if style not in ("compact", "natural"):
        raise ValueError("style must be 'compact' or 'natural'")
    from ecore_lite.korean_pilot import to_compact_example
    from ecore_lite.korean_task import build_pilot_dataset, generate_balanced_eval_examples

    ds = build_pilot_dataset(
        seed=data_seed,
        train_per_length=train_per_length,
        eval_per_answer=eval_per_answer,
        benchmarks=("box_move",),
    )
    id_natural = generate_balanced_eval_examples(
        "box_move",
        lengths=tuple(range(1, 9)),
        per_answer=eval_per_answer,
        seed=int(data_seed) + 1009,
        split="id",
    )
    train, id_eval, ood_eval = list(ds.train), list(id_natural), list(ds.ood)
    if style == "compact":
        train = [to_compact_example(e) for e in train]
        id_eval = [to_compact_example(e) for e in id_eval]
        ood_eval = [to_compact_example(e) for e in ood_eval]
    return BoxBenchmark(
        train=train, id_eval=id_eval, ood_eval=ood_eval,
        style=style, data_seed=int(data_seed),
    )


def box_sequences_from_examples(
    examples: Sequence[Any], knowledge: BoxKnowledgePack
) -> list[CoreSequence]:
    out: list[CoreSequence] = []
    for example in examples:
        parsed = knowledge.parse_box_prompt(example.prompt)
        if parsed.start_state_id != knowledge.state_id(example.start_state):
            raise ValueError(f"start-state mismatch for {example.id}")
        metadata_ops = tuple(knowledge.operation_id(op) for op in example.operations)
        if parsed.operation_ids != metadata_ops:
            raise ValueError(f"operation parse mismatch for {example.id}")
        metadata_trace = tuple(knowledge.state_id(s) for s in example.state_trace)
        if parsed.expected_state_ids != metadata_trace:
            raise ValueError(f"box transition mismatch for {example.id}")
        if parsed.query_position != example.query:
            raise ValueError(f"query parse mismatch for {example.id}")
        if parsed.expected_answer != example.answer:
            raise ValueError(f"answer derivation mismatch for {example.id}")
        out.append(
            CoreSequence(
                start_state=parsed.start_state_id,
                operation_ids=parsed.operation_ids,
                state_after=parsed.expected_state_ids[1:],
            )
        )
    return out


def sample_box_core_batch(
    knowledge: BoxKnowledgePack,
    batch_size: int,
    min_length: int,
    max_length: int,
    *,
    generator: torch.Generator,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    if not (1 <= min_length <= max_length):
        raise ValueError("invalid training length range")
    lengths_cpu = torch.randint(
        int(min_length), int(max_length) + 1, (batch_size,), generator=generator
    )
    lmax = int(lengths_cpu.max().item())
    starts_cpu = torch.randint(0, knowledge.n_states, (batch_size,), generator=generator)
    ops_cpu = torch.randint(0, knowledge.n_operations, (batch_size, lmax), generator=generator)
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


def _aggregate_box_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = (
        "state_token_accuracy", "thought_exact_accuracy", "answer_accuracy",
        "completion_exact_accuracy", "verified_rate", "format_rate",
    )

    def one(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0}
        res: dict[str, Any] = {"n": len(subset)}
        for key in keys:
            vals = [float(r[key]) for r in subset if key in r]
            res[key] = float(mean(vals)) if vals else None
        return res

    out = {"overall": one(rows), "by_length": {}}
    for length in sorted({int(r["length"]) for r in rows}):
        out["by_length"][str(length)] = one([r for r in rows if int(r["length"]) == length])
    return out


def evaluate_box_system(
    system, examples: Sequence[Any], *, batch_size: int = 128
) -> dict[str, Any]:
    """Evaluate Korean prompt → full state thought → queried object answer."""
    knowledge: BoxKnowledgePack = system.knowledge
    rows: list[dict[str, Any]] = []
    gold_traces = []
    for example in examples:
        parsed = knowledge.parse_box_prompt(example.prompt)
        gold = tuple(knowledge.state_id(s) for s in example.state_trace)
        if parsed.expected_state_ids != gold:
            raise ValueError(f"knowledge-rule mismatch with benchmark for {example.id}")
        gold_traces.append(gold)
    for start in range(0, len(examples), batch_size):
        chunk = list(examples[start : start + batch_size])
        answers = system.answer_batch([e.prompt for e in chunk])
        for example, answer, gold in zip(chunk, answers, gold_traces[start : start + batch_size]):
            pred = tuple(answer.predicted_state_ids)
            correct_states = sum(int(a == b) for a, b in zip(pred, gold))
            rows.append(
                {
                    "length": int(example.length),
                    "n_states": len(gold),
                    "state_token_accuracy": correct_states / max(1, len(gold)),
                    "thought_exact_accuracy": float(pred == gold),
                    "answer_accuracy": float(answer.verification.answer_ok),
                    "completion_exact_accuracy": float(pred == gold and answer.verification.answer_ok),
                    "verified_rate": float(answer.verification.ok),
                    "format_rate": float(answer.verification.format_ok),
                    "first_transition_error_index": answer.verification.first_transition_error_index,
                }
            )
    return _aggregate_box_rows(rows)


__all__ = [
    "BoxBenchmark", "load_box_benchmark", "box_sequences_from_examples",
    "sample_box_core_batch", "evaluate_box_system",
]
