"""Extra evaluation helper for parser+core integration against benchmark gold."""
from __future__ import annotations

from statistics import mean
from typing import Any, Sequence


def evaluate_parser_against_benchmark(
    system, examples: Sequence[Any], knowledge
) -> dict[str, Any]:
    """Measure end-to-end correctness using benchmark gold, tolerating parse errors.

    The standard ``evaluate_color_system`` asserts that the parser and knowledge
    reproduce benchmark gold exactly.  For a *learned* parser we instead need
    to count its errors, so this helper never raises when parsing mislabels an
    example; it records the resulting correctness as false.
    """
    rows = []
    for example in examples:
        gold_ids = tuple(int(knowledge.state_id(s)) for s in example.state_trace)
        try:
            answer = system.answer(example.prompt)
        except Exception:
            rows.append({
                "length": int(example.length),
                "thought_exact_accuracy": 0.0,
                "answer_accuracy": 0.0,
                "verified_rate": 0.0,
            })
            continue
        pred_ids = tuple(int(v) for v in answer.predicted_state_ids)
        thought_ok = pred_ids == gold_ids
        answer_ok = str(answer.answer) == str(example.answer)
        verified_ok = bool(answer.verification.ok and thought_ok and answer_ok)
        rows.append({
            "length": int(example.length),
            "thought_exact_accuracy": float(thought_ok),
            "answer_accuracy": float(answer_ok),
            "verified_rate": float(verified_ok),
        })

    def one(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0}
        return {
            "n": len(subset),
            "thought_exact_accuracy": float(mean(r["thought_exact_accuracy"] for r in subset)),
            "answer_accuracy": float(mean(r["answer_accuracy"] for r in subset)),
            "verified_rate": float(mean(r["verified_rate"] for r in subset)),
        }

    result = {"overall": one(rows), "by_length": {}}
    for length in sorted({int(r["length"]) for r in rows}):
        result["by_length"][str(length)] = one([r for r in rows if int(r["length"]) == length])
    return result


__all__ = ["evaluate_parser_against_benchmark"]
