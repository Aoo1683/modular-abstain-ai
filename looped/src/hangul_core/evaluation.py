"""Evaluation helpers for the modular HANGUL-CORE color-rewrite prototype."""
from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any, Sequence

import torch

from .data import CoreSequence, pad_core_sequences
from .knowledge import KoreanKnowledgePack


def _json_float(value: Any) -> Any:
    if isinstance(value, float):
        return float(value)
    return value


def _aggregate_rows(rows: list[dict[str, Any]], keys: Sequence[str]) -> dict[str, Any]:
    total = len(rows)

    def one(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0}
        result = {"n": len(subset)}
        for key in keys:
            values = [float(r[key]) for r in subset if key in r and r[key] is not None]
            result[key] = float(mean(values)) if values else None
        return result

    result = {"overall": one(rows), "by_length": {}}
    lengths = sorted({int(r["length"]) for r in rows})
    for length in lengths:
        result["by_length"][str(length)] = one(
            [r for r in rows if int(r["length"]) == length]
        )
    return result


@torch.inference_mode()
def evaluate_core(
    core,
    sequences: Sequence[CoreSequence],
    *,
    batch_size: int = 256,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Evaluate raw core state predictions on operation sequences."""
    was_training = core.training
    core.eval()
    rows: list[dict[str, Any]] = []
    try:
        for start in range(0, len(sequences), batch_size):
            chunk = list(sequences[start : start + batch_size])
            batch = pad_core_sequences(chunk)
            starts = batch["start_state"].to(device)
            ops = batch["op_ids"].to(device)
            lengths = batch["lengths"].to(device)
            targets = batch["targets"].to(device)
            logits = core(starts, ops, lengths)
            pred = logits.argmax(dim=-1)
            lmax = ops.shape[1]
            mask = torch.arange(lmax, device=device).unsqueeze(0) < lengths.unsqueeze(1)
            correct = pred.eq(targets)
            for row, seq in enumerate(chunk):
                valid = mask[row]
                row_correct = correct[row] & valid
                total_valid = int(valid.sum().item())
                correct_count = int(row_correct.sum().item())
                thought_ok = bool(correct_count == total_valid)
                answer_ok = bool(pred[row, seq.length - 1].item() == seq.answer)
                rows.append(
                    {
                        "length": seq.length,
                        "step_accuracy": correct_count / max(1, total_valid),
                        "step_correct": correct_count,
                        "step_total": total_valid,
                        "answer_accuracy": float(answer_ok),
                        "thought_exact_accuracy": float(thought_ok),
                        "completion_exact_accuracy": float(thought_ok and answer_ok),
                    }
                )
    finally:
        core.train(was_training)
    return _aggregate_rows(
        rows,
        [
            "step_accuracy", "answer_accuracy", "thought_exact_accuracy",
            "completion_exact_accuracy",
        ],
    )


def evaluate_color_system(
    system,
    examples: Sequence[Any],
    *,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Evaluate the full Korean-prompt -> Korean-thought-answer system.

    The knowledge layer parses each Korean prompt; the core predicts state ids;
    the realizer emits Korean; the separate verifier checks the emitted trace.
    Metrics count exact all-state-thought, final answer, verified envelope and
    per-state token accuracy.  No gold completion is visible to the system.
    """
    knowledge: KoreanKnowledgePack = system.knowledge
    rows: list[dict[str, Any]] = []
    # Assert that the benchmark's native gold trace equals the one derived by
    # the external knowledge rules (this is a data/knowledge consistency check).
    gold_traces = []
    for example in examples:
        parsed = knowledge.parse_color_prompt(example.prompt)
        gold_ids = tuple(knowledge.state_id(s) for s in example.state_trace)
        if parsed.expected_state_ids != gold_ids:
            raise ValueError(f"knowledge-rule mismatch with benchmark for {example.id}")
        gold_traces.append(gold_ids)
    for start in range(0, len(examples), batch_size):
        chunk = list(examples[start : start + batch_size])
        answers = system.answer_batch([e.prompt for e in chunk])
        for example, answer, gold_ids in zip(
            chunk, answers, gold_traces[start : start + batch_size]
        ):
            pred_ids = tuple(answer.predicted_state_ids)
            total_states = len(gold_ids)
            correct_states = sum(int(a == b) for a, b in zip(pred_ids, gold_ids))
            # If prediction length differs, missing/extra states count wrong.
            state_acc = correct_states / max(1, total_states)
            if len(pred_ids) != len(gold_ids):
                state_acc = correct_states / max(1, total_states, len(pred_ids))
            report = answer.verification
            rows.append(
                {
                    "length": int(example.length),
                    "n_states": total_states,
                    "state_token_accuracy": state_acc,
                    "thought_exact_accuracy": float(pred_ids == gold_ids),
                    "answer_accuracy": float(pred_ids[-1] == gold_ids[-1]),
                    "completion_exact_accuracy": float(pred_ids == gold_ids),
                    "verified_rate": float(report.ok),
                    "format_rate": float(report.format_ok),
                    "transition_ok_rate": float(report.transitions_ok),
                    "first_transition_error_index": report.first_transition_error_index,
                }
            )
    result = _aggregate_rows(
        rows,
        [
            "state_token_accuracy", "thought_exact_accuracy", "answer_accuracy",
            "completion_exact_accuracy", "verified_rate", "format_rate",
            "transition_ok_rate",
        ],
    )
    return result


__all__ = ["evaluate_core", "evaluate_color_system"]
