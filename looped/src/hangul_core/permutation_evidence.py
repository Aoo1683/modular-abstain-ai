"""E33: partial permutation evidence, candidate answers, and active probe choice."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PartialPermutationStatus:
    n_states: int
    status: str                  # decided | ambiguous | inconsistent
    n_candidates: int
    candidate_answers: tuple[int, ...]
    query_state: int
    probe_state: int | None      # state whose outcome should be asked next
    n_given_demos: int


def analyze_partial_permutation(
    demo_before, demo_after, query: int, n_states: int
) -> PartialPermutationStatus:
    """Enumerate partial bijections and decide whether query is determined."""
    if len(demo_before) != len(demo_after):
        raise ValueError("demo before/after length mismatch")
    if query < 0 or query >= n_states:
        raise ValueError("query out of range")
    mapping: dict[int, int] = {}
    for b, a in zip(demo_before, demo_after):
        if not (0 <= int(b) < n_states and 0 <= int(a) < n_states):
            raise ValueError("state out of range")
        b, a = int(b), int(a)
        if b in mapping and mapping[b] != a:
            return PartialPermutationStatus(
                n_states, "inconsistent", 0, (), query, None, len(mapping)
            )
        mapping[b] = a
    if len(set(mapping.values())) != len(mapping):
        return PartialPermutationStatus(
            n_states, "inconsistent", 0, (), query, None, len(mapping)
        )
    remaining_inputs = [q for q in range(n_states) if q not in mapping]
    remaining_outputs = sorted(set(range(n_states)) - set(mapping.values()))
    n_candidates = math.factorial(len(remaining_inputs))
    if query in mapping:
        answers = (mapping[query],)
        return PartialPermutationStatus(
            n_states, "decided", n_candidates, answers, query, None, len(mapping)
        )
    answers = tuple(remaining_outputs)
    if len(answers) == 1:
        return PartialPermutationStatus(
            n_states, "decided", n_candidates, answers, query, None, len(mapping)
        )
    # Under a uniform prior over consistent permutations, any unobserved input
    # other than the query is equally informative. Choose the smallest one.
    probe = next(q for q in remaining_inputs if q != query)
    return PartialPermutationStatus(
        n_states, "ambiguous", n_candidates, answers, query, probe, len(mapping)
    )


def add_demo(demo_before, demo_after, probe_state: int, probe_output: int):
    return tuple(demo_before) + (int(probe_state),), tuple(demo_after) + (int(probe_output),)


def render_partial_status(status: PartialPermutationStatus, state_names) -> str:
    if status.status == "decided":
        return f"주어진 예시로 질문의 답은 '{state_names[status.candidate_answers[0]]}' 하나로 정해집니다."
    if status.status == "inconsistent":
        return "예시들이 하나의 순열과 맞지 않아 확정할 수 없습니다. 예시를 확인해 주세요."
    choices = " / ".join(state_names[a] for a in status.candidate_answers)
    return (
        f"예시만으로는 질문의 답을 하나로 정할 수 없습니다. 가능한 답은 {choices}입니다. "
        f"예를 들어 '{state_names[status.probe_state]} 다음에는 무엇이 되는지'를 알려주세요."
    )


__all__ = [
    "PartialPermutationStatus", "analyze_partial_permutation", "add_demo",
    "render_partial_status",
]
