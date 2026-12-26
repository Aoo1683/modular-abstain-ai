"""E66: budgeted, falsification-first self-questioning loop over internal methods."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class MethodOutcome:
    method: str
    status: str                    # decided | ambiguous | inconsistent
    answer_candidates: tuple[object, ...]
    calls: int = 0
    detail: str = ""


@dataclass
class SelfQuestioningResult:
    status: str                    # solved | needs_probe
    answer: object | None
    answer_candidates: tuple[object, ...]
    attempts: list[MethodOutcome] = field(default_factory=list)
    termination: str = ""


class BudgetedSelfQuestioningLoop:
    """Try ordered internal methods; never ask unlimited retries.

    A union of candidate answers over all evaluated methods is kept.  This is
    deliberately conservative: an answer is accepted only when that union is a
    singleton.  Merely having one method return a unique answer while another
    method still has different survivors is divergence, not resolution.
    """

    def __init__(self, methods: list[tuple[str, Callable]], max_steps: int = 3):
        self.methods = list(methods)
        self.max_steps = int(max_steps)

    def run(self, before, after, query: int) -> SelfQuestioningResult:
        before = tuple(int(x) for x in before)
        after = tuple(int(y) for y in after)
        query = int(query)
        possible: set[object] = set()
        attempts: list[MethodOutcome] = []
        seen_states = set()
        for name, run_method in self.methods[: self.max_steps]:
            out = run_method(before, after, query)
            attempts.append(out)
            if out.status == "decided":
                possible.update(out.answer_candidates)
            elif out.status == "ambiguous":
                possible.update(out.answer_candidates)
            # inconsistent adds no surviving answer.
            if len(possible) == 1:
                return SelfQuestioningResult(
                    "solved", next(iter(possible)), tuple(sorted(possible)),
                    attempts, "singleton_union",
                )
            signature = (out.status, tuple(out.answer_candidates), tuple(sorted(possible)))
            if signature in seen_states:
                return SelfQuestioningResult(
                    "needs_probe", None, tuple(sorted(possible)), attempts,
                    "duplicate_state",
                )
            seen_states.add(signature)
        termination = "budget_exhausted"
        if not possible:
            termination = "no_surviving_hypotheses"
        return SelfQuestioningResult(
            "needs_probe", None, tuple(sorted(possible)), attempts, termination,
        )


__all__ = ["MethodOutcome", "SelfQuestioningResult", "BudgetedSelfQuestioningLoop"]
