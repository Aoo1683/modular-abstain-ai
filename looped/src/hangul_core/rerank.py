"""Inference-time verifier-guided reranking for HANGUL-CORE state paths.

Candidate state paths are produced only from the learned core's per-step
log-probabilities with beam search.  The external knowledge layer is used only
after generation, as a verifier, to select the highest-probability candidate
whose complete Korean thought trace and answer are rule-valid.  It is never
used to expand or prune the beam with transition-table knowledge.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .box_data import load_box_benchmark
from .data import load_color_benchmark


@dataclass(frozen=True)
class BeamCandidate:
    path: tuple[int, ...]
    logprob: float
    rank: int


def beam_state_paths(logits: torch.Tensor, width: int) -> list[BeamCandidate]:
    """Exact beam search over a product of per-step state log-softmaxes.

    Input ``logits`` is [L, n_states] for one prompt.  This function does not
    receive a knowledge pack or transition table.
    """
    if logits.ndim != 2:
        raise ValueError("logits must be [L, n_states]")
    width = max(1, int(width))
    l = int(logits.shape[0])
    logp = F.log_softmax(logits.detach().float().cpu(), dim=-1)
    beams: list[tuple[float, tuple[int, ...]]] = [(0.0, ())]
    for step in range(l):
        n = int(logp.shape[1])
        expanded = [
            (score + float(logp[step, state]), path + (state,))
            for score, path in beams
            for state in range(n)
        ]
        expanded.sort(key=lambda item: (-item[0], item[1]))
        beams = expanded[:width]
    return [
        BeamCandidate(path=path, logprob=score, rank=rank)
        for rank, (score, path) in enumerate(beams)
    ]


def _core_logits_for_prompt(system, prompt: str, task: str) -> tuple[Any, torch.Tensor]:
    if task == "color_rewrite":
        parsed = system.knowledge.parse_color_prompt(prompt)
    elif task == "box_move":
        parsed = system.knowledge.parse_box_prompt(prompt)
    else:
        raise ValueError(f"unknown task {task!r}")
    starts = torch.tensor([parsed.start_state_id], dtype=torch.long, device=system.device)
    ops = torch.tensor([parsed.operation_ids], dtype=torch.long, device=system.device)
    lengths = torch.tensor([parsed.length], dtype=torch.long, device=system.device)
    system.core.eval()
    with torch.inference_mode():
        logits = system.core(starts, ops, lengths)[0, : parsed.length].detach().cpu()
    return parsed, logits


def _realize_candidate(system, task: str, parsed, path: tuple[int, ...]):
    state_ids = (parsed.start_state_id,) + path
    if task == "color_rewrite":
        return system.realizer.realize(state_ids)
    if task == "box_move":
        return system.realizer.realize(state_ids, parsed.query_position_id)
    raise ValueError(f"unknown task {task!r}")


def rerank_answer(system, prompt: str, *, width: int, task: str) -> dict[str, Any]:
    """Select the first verifier-passing beam candidate, else beam top-1."""
    parsed, logits = _core_logits_for_prompt(system, prompt, task)
    candidates = beam_state_paths(logits, width)
    chosen = None
    checked = 0
    for candidate in candidates:
        realized = _realize_candidate(system, task, parsed, candidate.path)
        report = system.verifier.verify(prompt, realized.completion)
        checked += 1
        if report.ok:
            chosen = (candidate, realized, report)
            break
    if chosen is None:
        candidate = candidates[0]
        realized = _realize_candidate(system, task, parsed, candidate.path)
        report = system.verifier.verify(prompt, realized.completion)
        chosen = (candidate, realized, report)
    candidate, realized, report = chosen
    return {
        "parsed": parsed,
        "candidate": candidate,
        "state_after": candidate.path,
        "answer": realized.answer,
        "completion": realized.completion,
        "verification": report,
        "verified": bool(report.ok),
        "checked_candidates": checked,
        "beam_width": int(width),
    }


def evaluate_rerank(
    system,
    examples: Sequence[Any],
    *,
    widths: Sequence[int] = (1, 4, 16, 64, 256),
    task: str = "color_rewrite",
) -> dict[str, Any]:
    """Evaluate beam+verifier reranking on a fixed benchmark split."""
    per_width: dict[int, list[dict[str, Any]]] = {int(w): [] for w in widths}
    for example in examples:
        parsed, logits = _core_logits_for_prompt(system, example.prompt, task)
        gold_after = tuple(
            int(system.knowledge.state_id(s)) for s in example.state_trace[1:]
        )
        for width in widths:
            candidates = beam_state_paths(logits, width)
            chosen = None
            checked = 0
            for candidate in candidates:
                realized = _realize_candidate(system, task, parsed, candidate.path)
                report = system.verifier.verify(example.prompt, realized.completion)
                checked += 1
                if report.ok:
                    chosen = (candidate, realized, report)
                    break
            if chosen is None:
                candidate = candidates[0]
                realized = _realize_candidate(system, task, parsed, candidate.path)
                report = system.verifier.verify(example.prompt, realized.completion)
                chosen = (candidate, realized, report)
            candidate, realized, report = chosen
            top1 = candidates[0].path
            per_width[int(width)].append(
                {
                    "length": int(example.length),
                    "top1_thought_exact": float(top1 == gold_after),
                    "candidate_contains_gold": float(any(c.path == gold_after for c in candidates)),
                    "thought_exact": float(candidate.path == gold_after),
                    "answer_correct": float(str(realized.answer) == str(example.answer)),
                    "verified": float(report.ok),
                    "answer_accuracy": float(str(realized.answer) == str(example.answer)),
                    "reranked_over_top1": float(candidate.rank > 0),
                    "checked_candidates": float(checked),
                }
            )
    out: dict[str, Any] = {"widths": [int(w) for w in widths], "by_width": {}}
    for width in widths:
        rows = per_width[int(width)]
        def agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
            if not subset:
                return {"n": 0}
            return {
                "n": len(subset),
                **{
                    key: float(mean(float(row[key]) for row in subset))
                    for key in (
                        "top1_thought_exact", "candidate_contains_gold",
                        "thought_exact", "answer_correct", "verified",
                        "reranked_over_top1", "checked_candidates",
                    )
                },
            }
        result = {"overall": agg(rows), "by_length": {}}
        for length in sorted({int(r["length"]) for r in rows}):
            result["by_length"][str(length)] = agg(
                [r for r in rows if int(r["length"]) == length]
            )
        out["by_width"][str(int(width))] = result
    return out


__all__ = ["BeamCandidate", "beam_state_paths", "rerank_answer", "evaluate_rerank"]
