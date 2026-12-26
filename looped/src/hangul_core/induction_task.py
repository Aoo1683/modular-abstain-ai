"""E16: infer a hidden permutation rule from demonstrations using the core itself.

The prompt does not name the operation.  Only two before→after demonstrations
and a query state are shown.  Candidate operations are known only by their ids
(from the task's finite operation alphabet); the learned core simulates each
candidate and likelihoods over observed demonstrations identify the rule.
The transition table is used only to create the benchmark gold.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Sequence

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class InductionExample:
    task: str
    id: str
    prompt: str
    demo_before: tuple[int, ...]
    demo_after: tuple[int, ...]
    query_start: int
    repeats: int
    gold_op: int
    gold_after: tuple[int, ...]
    gold_answer: str


@dataclass(frozen=True)
class ParsedInduction:
    demo_before: tuple[int, ...]
    demo_after: tuple[int, ...]
    query_start: int
    repeats: int


def _prompt(knowledge, before: Sequence[int], after: Sequence[int], query: int, repeats: int) -> str:
    lines = ["숨은 규칙을 예시로 알려줄게."]
    for i, (b, a) in enumerate(zip(before, after), start=1):
        lines.append(
            f"예시{i}: {knowledge.state_name(b)}→{knowledge.state_name(a)}"
        )
    lines.append(
        f"질문: {knowledge.state_name(query)}에 이 규칙을 {repeats}번 적용하면?"
    )
    return "\n".join(lines) + "\n"


def parse_induction_prompt(prompt: str, knowledge) -> ParsedInduction:
    """Deterministic surface parser for the induction prompt template."""
    lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
    demos_before, demos_after = [], []
    question = None
    for line in lines:
        if line.startswith("예시"):
            body = line.split(":", 1)[1].strip()
            left, right = [part.strip() for part in body.split("→")]
            demos_before.append(knowledge.state_id(left))
            demos_after.append(knowledge.state_id(right))
        elif line.startswith("질문"):
            question = line.split(":", 1)[1].strip()
    if question is None or not demos_before:
        raise ValueError("not an induction prompt")
    # question starts with a known state name followed by 에 이 규칙을 / 번
    start_text = question.split("에 이 규칙을", 1)[0].strip()
    query_start = knowledge.state_id(start_text)
    import re
    m = re.search(r"(\d+)번", question)
    if m is None:
        raise ValueError("question missing repeat count")
    return ParsedInduction(
        demo_before=tuple(demos_before), demo_after=tuple(demos_after),
        query_start=int(query_start), repeats=int(m.group(1)),
    )


def build_color_induction(knowledge) -> list[InductionExample]:
    examples: list[InductionExample] = []
    n = knowledge.n_states
    for op in range(knowledge.n_operations):
        for a, b in combinations(range(n), 2):
            after = (knowledge.apply_operation(a, op), knowledge.apply_operation(b, op))
            query = next(s for s in range(n) if s not in (a, b))
            for repeats in (1, 2, 4, 8):
                gold_after = knowledge.apply_sequence(query, [op] * repeats)
                prompt = _prompt(knowledge, (a, b), after, query, repeats)
                examples.append(InductionExample(
                    task="color_rewrite",
                    id=f"color_induct/op{op}/d{a},{b}/q{query}/k{repeats}",
                    prompt=prompt,
                    demo_before=(a, b), demo_after=after,
                    query_start=query, repeats=repeats, gold_op=op,
                    gold_after=gold_after[1:],
                    gold_answer=knowledge.state_name(gold_after[-1]),
                ))
    return examples


def build_number_induction(knowledge) -> list[InductionExample]:
    examples: list[InductionExample] = []
    n = knowledge.n_states
    for op in range(knowledge.n_operations):
        for a in range(n):
            b = (a + 3) % n
            query = (a + 7) % n
            after = (knowledge.apply_operation(a, op), knowledge.apply_operation(b, op))
            for repeats in (1, 2, 4, 8):
                gold_after = knowledge.apply_sequence(query, [op] * repeats)
                prompt = _prompt(knowledge, (a, b), after, query, repeats)
                examples.append(InductionExample(
                    task="number_mod10",
                    id=f"number_induct/op{op}/d{a},{b}/q{query}/k{repeats}",
                    prompt=prompt,
                    demo_before=(a, b), demo_after=after,
                    query_start=query, repeats=repeats, gold_op=op,
                    gold_after=gold_after[1:],
                    gold_answer=knowledge.state_name(gold_after[-1]),
                ))
    return examples


def transition_loglikelihoods(system, n_states: int, n_operations: int) -> torch.Tensor:
    """[n_states, n_operations, n_states] log-prob of one-step outcomes from core only."""
    starts = torch.arange(n_states).repeat_interleave(n_operations).to(system.device)
    ops = torch.arange(n_operations).repeat(n_states).unsqueeze(1).to(system.device)
    lengths = torch.ones_like(ops[:, 0])
    system.core.eval()
    with torch.inference_mode():
        logits = system.core(starts, ops, lengths)[:, 0, :]
        logp = F.log_softmax(logits.float(), dim=-1)
    return logp.reshape(n_states, n_operations, n_states).detach().cpu()


def infer_rule(example: InductionExample, logp: torch.Tensor) -> tuple[int, tuple[float, ...]]:
    """Score every candidate operation by its likelihood on the demonstrations."""
    scores = torch.zeros(logp.shape[1], dtype=torch.float32)
    for b, a in zip(example.demo_before, example.demo_after):
        scores += logp[b, :, a]
    probs = F.softmax(scores, dim=-1)
    return int(scores.argmax()), tuple(float(p) for p in probs.tolist())


def rule_evidence(
    demo_before: Sequence[int],
    demo_after: Sequence[int],
    logp: torch.Tensor,
) -> dict:
    """Return an over-inference-aware decision from core's hard predictions.

    status:
      decided       exactly one candidate matches every demonstration
      ambiguous     multiple candidates match every demonstration
      inconsistent  no candidate matches every demonstration
    """
    pred = logp.argmax(dim=-1)  # [state, candidate op] → predicted next state
    n_demos = len(demo_before)
    matches = [
        sum(int(pred[b, op]) == a for b, a in zip(demo_before, demo_after))
        for op in range(logp.shape[1])
    ]
    consistent = [op for op, m in enumerate(matches) if m == n_demos]
    max_votes = max(matches)
    vote_candidates = [op for op, m in enumerate(matches) if m == max_votes]
    if len(consistent) == 1:
        status = "decided"
    elif len(consistent) > 1:
        status = "ambiguous"
    else:
        status = "inconsistent"
    return {
        "status": status,
        "candidates": consistent,
        "vote_candidates": vote_candidates,
        "max_votes": max_votes,
        "n_demos": n_demos,
        "match_counts": matches,
    }


def render_rule_decision(knowledge, decision: dict, *, answer: str | None = None) -> str:
    """Deterministic Korean reply that never forces a single answer when ambiguous."""
    names = [knowledge.operation_names[i] for i in decision["candidates"]]
    status = decision["status"]
    if status == "decided":
        text = f"예시가 숨은 규칙을 하나로 정합니다: '{names[0]}'."
        if answer is not None:
            text += f" 질문의 답은 '{answer}'입니다."
        return text
    if status == "ambiguous":
        return (
            "예시만으로는 숨은 규칙을 하나로 정할 수 없습니다. "
            f"가능한 규칙은 {' / '.join(repr(n) for n in names)}입니다. "
            "예시를 하나 더 주세요."
        )
    # No candidate matches all observations. Never turn a plural/noisy observation
    # into a confident single answer.
    vote_names = [knowledge.operation_names[i] for i in decision["vote_candidates"]]
    note = " / ".join(f"'{n}'" for n in vote_names[:3])
    return (
        "예시들이 서로 맞지 않아 숨은 규칙을 확정할 수 없습니다. "
        f"참고로 최다 일치 후보는 {note}이지만 확정하지 않습니다. "
        "예시를 다시 확인해 주세요."
    )


def discriminating_demo_states(logp: torch.Tensor, candidates: Sequence[int]) -> list[int]:
    """States where candidate operations predict different next states.

    Used to ask for an informative additional demonstration without revealing
    which candidate is correct.
    """
    pred = logp.argmax(dim=-1)  # [state, op] → predicted next state
    candidates = list(candidates)
    return [
        s for s in range(pred.shape[0])
        if len({int(pred[s, op]) for op in candidates}) > 1
    ]


def apply_inferred(system, start: int, op: int, repeats: int) -> tuple[int, ...]:
    starts = torch.tensor([start], dtype=torch.long, device=system.device)
    ops = torch.full((1, repeats), op, dtype=torch.long, device=system.device)
    lengths = torch.tensor([repeats], dtype=torch.long, device=system.device)
    system.core.eval()
    with torch.inference_mode():
        logits = system.core(starts, ops, lengths)[0]
    return tuple(int(v) for v in logits.argmax(dim=-1).cpu().tolist())


__all__ = [
    "InductionExample", "ParsedInduction", "parse_induction_prompt",
    "build_color_induction", "build_number_induction",
    "transition_loglikelihoods", "infer_rule", "apply_inferred",
    "rule_evidence", "render_rule_decision",
    "discriminating_demo_states",
]
