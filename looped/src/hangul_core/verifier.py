"""Rule-grounded verification of Korean thought traces.

This verifier uses only the external knowledge pack, never the core's logits.
It is therefore a separate checking layer for candidate Korean thoughts and
answers, usable as an inference-time gate or as a data-quality check.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

from .knowledge import KoreanKnowledgePack, PromptParseError


@dataclass(frozen=True)
class VerificationReport:
    ok: bool
    format_ok: bool
    prompt_parse_ok: bool
    transitions_ok: bool
    answer_ok: bool
    answer_matches_last_thought: bool
    first_transition_error_index: Optional[int]
    parsed_state_ids: tuple[int, ...]
    parsed_answer: str
    expected_state_ids: tuple[int, ...]
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "format_ok": self.format_ok,
            "prompt_parse_ok": self.prompt_parse_ok,
            "transitions_ok": self.transitions_ok,
            "answer_ok": self.answer_ok,
            "answer_matches_last_thought": self.answer_matches_last_thought,
            "first_transition_error_index": self.first_transition_error_index,
            "parsed_state_ids": list(self.parsed_state_ids),
            "parsed_answer": self.parsed_answer,
            "expected_state_ids": list(self.expected_state_ids),
            "issues": list(self.issues),
        }


class KoreanTraceVerifier:
    def __init__(self, knowledge: KoreanKnowledgePack):
        self.knowledge = knowledge
        s = knowledge.surface
        self._envelope = re.compile(
            "^"
            + re.escape(s.thought_open)
            + r"(?P<thought>.*?)"
            + re.escape(s.thought_close)
            + re.escape(s.answer_open)
            + r"(?P<answer>.*?)"
            + re.escape(s.answer_close)
            + "$",
            re.DOTALL,
        )

    def _failed(
        self,
        issues: list[str],
        *,
        prompt_parse_ok: bool,
        expected_state_ids: tuple[int, ...] = (),
    ) -> VerificationReport:
        return VerificationReport(
            ok=False,
            format_ok=False,
            prompt_parse_ok=prompt_parse_ok,
            transitions_ok=False,
            answer_ok=False,
            answer_matches_last_thought=False,
            first_transition_error_index=None,
            parsed_state_ids=(),
            parsed_answer="",
            expected_state_ids=expected_state_ids,
            issues=tuple(issues),
        )

    def verify(self, prompt: str, completion: str) -> VerificationReport:
        issues: list[str] = []
        try:
            parsed_prompt = self.knowledge.parse_color_prompt(prompt)
        except PromptParseError as exc:
            return self._failed([f"prompt_parse: {exc}"], prompt_parse_ok=False)
        expected = parsed_prompt.expected_state_ids
        if not isinstance(completion, str):
            return self._failed(
                ["completion is not a string"],
                prompt_parse_ok=True,
                expected_state_ids=expected,
            )
        match = self._envelope.fullmatch(completion.strip())
        if match is None:
            return self._failed(
                ["completion does not match the Korean thought/answer envelope"],
                prompt_parse_ok=True,
                expected_state_ids=expected,
            )
        arrow = self.knowledge.surface.arrow
        raw_states = tuple(part.strip() for part in match.group("thought").split(arrow))
        if not raw_states or any(not part for part in raw_states):
            return self._failed(
                ["thought must contain non-empty arrow-separated state names"],
                prompt_parse_ok=True,
                expected_state_ids=expected,
            )
        try:
            parsed_state_ids = tuple(self.knowledge.state_id(part) for part in raw_states)
        except KeyError as exc:
            return self._failed(
                [f"unknown state in thought: {exc}"],
                prompt_parse_ok=True,
                expected_state_ids=expected,
            )
        parsed_answer = match.group("answer").strip()
        if not parsed_answer:
            return self._failed(
                ["answer must be non-empty"],
                prompt_parse_ok=True,
                expected_state_ids=expected,
            )
        try:
            parsed_answer_id = self.knowledge.state_id(parsed_answer)
        except KeyError:
            parsed_answer_id = None
            issues.append(f"unknown answer state: {parsed_answer!r}")

        first_error: Optional[int] = None
        if len(parsed_state_ids) != len(expected):
            first_error = min(len(parsed_state_ids), len(expected))
            issues.append(
                f"thought has {len(parsed_state_ids)} states, expected {len(expected)}"
            )
        else:
            for index, (got, want) in enumerate(zip(parsed_state_ids, expected)):
                if got != want:
                    if first_error is None:
                        first_error = index
                    issues.append(
                        f"state {index}: thought {self.knowledge.state_name(got)!r} "
                        f"!= rule-derived {self.knowledge.state_name(want)!r}"
                    )
        transitions_ok = first_error is None and len(parsed_state_ids) == len(expected)
        answer_ok = parsed_answer_id == parsed_prompt.expected_answer_state_id
        answer_matches_last_thought = (
            parsed_answer_id is not None
            and len(parsed_state_ids) > 0
            and parsed_answer_id == parsed_state_ids[-1]
        )
        if not answer_ok:
            expected_name = self.knowledge.state_name(parsed_prompt.expected_answer_state_id)
            issues.append(f"answer {parsed_answer!r} != knowledge-derived {expected_name!r}")
        ok = bool(
            transitions_ok
            and answer_ok
            and len(parsed_state_ids) == len(expected)
        )
        return VerificationReport(
            ok=ok,
            format_ok=True,
            prompt_parse_ok=True,
            transitions_ok=transitions_ok,
            answer_ok=answer_ok,
            answer_matches_last_thought=answer_matches_last_thought,
            first_transition_error_index=first_error,
            parsed_state_ids=parsed_state_ids,
            parsed_answer=parsed_answer,
            expected_state_ids=expected,
            issues=tuple(issues),
        )


__all__ = ["VerificationReport", "KoreanTraceVerifier"]
