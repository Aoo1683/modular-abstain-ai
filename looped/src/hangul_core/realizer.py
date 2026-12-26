"""Korean thought/answer surface realization for HANGUL-CORE.

The core predicts integer state ids.  This module is the only place that turns
those ids into Korean text (via the external knowledge pack), so the reasoning
core can be swapped without changing Korean output conventions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .knowledge import KoreanKnowledgePack


@dataclass(frozen=True)
class RealizedKoreanTrace:
    state_ids: tuple[int, ...]
    thought: str
    answer: str
    completion: str


class KoreanTraceRealizer:
    def __init__(self, knowledge: KoreanKnowledgePack):
        self.knowledge = knowledge

    def realize(self, state_ids: Sequence[int]) -> RealizedKoreanTrace:
        """Render a full state trace (including the start state) in Korean."""
        ids = tuple(int(i) for i in state_ids)
        if not ids:
            raise ValueError("state_ids must not be empty")
        names = tuple(self.knowledge.state_name(i) for i in ids)
        surface = self.knowledge.surface
        thought = surface.arrow.join(names)
        answer = names[-1]
        completion = (
            f"{surface.thought_open}{thought}{surface.thought_close}"
            f"{surface.answer_open}{answer}{surface.answer_close}"
        )
        return RealizedKoreanTrace(
            state_ids=ids, thought=thought, answer=answer, completion=completion
        )

    def realize_from(self, start_state_id: int, after_state_ids: Sequence[int]):
        """Render start + after-op state predictions as Korean thought+answer."""
        return self.realize((int(start_state_id),) + tuple(int(i) for i in after_state_ids))


__all__ = ["RealizedKoreanTrace", "KoreanTraceRealizer"]
