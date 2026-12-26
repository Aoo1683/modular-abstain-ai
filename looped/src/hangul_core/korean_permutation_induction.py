"""Korean surface wrapper for E22/E23 in-context permutation induction.

The model is a tiny sequence core; this module supplies Korean state names,
a fixed Korean demonstration prompt template, a parser, a simple realizer and
a local consistency check derived only from the shown demonstrations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from .permutation_induction import InContextPermutationCore


STATE_NAMES = ("빨강", "파랑", "노랑", "초록", "보라")
N_STATES = len(STATE_NAMES)
STATE_NAMES_BY_N = {
    5: STATE_NAMES,
    6: STATE_NAMES + ("하양",),
}


def state_names_for(n_states: int) -> tuple[str, ...]:
    if n_states not in STATE_NAMES_BY_N:
        raise ValueError(f"no Korean state names registered for n={n_states}")
    return STATE_NAMES_BY_N[n_states]


@dataclass(frozen=True)
class KoreanInductionPrompt:
    prompt: str
    demo_before: tuple[int, ...]
    demo_after: tuple[int, ...]
    query_state: int
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class KoreanInductionAnswer:
    prompt: str
    tokens: tuple[int, ...]
    answer_id: int
    answer: str
    thought: str
    completion: str
    ok: bool
    confidence: float = 0.0


def encode_episode(demo_before: Sequence[int], demo_after: Sequence[int], query: int, n_states: int = N_STATES) -> tuple[int, ...]:
    tokens: list[int] = []
    for b, a in zip(demo_before, demo_after):
        tokens.extend([int(b), int(n_states) + int(a)])
    tokens.append(2 * int(n_states) + int(query))
    return tuple(tokens)


def make_korean_prompt(
    demo_before: Sequence[int], demo_after: Sequence[int], query: int,
    *, state_names: Sequence[str] | None = None,
) -> str:
    names = tuple(state_names) if state_names is not None else state_names_for(len(demo_before) + 1)
    pairs = ", ".join(
        f"{names[int(b)]}→{names[int(a)]}"
        for b, a in zip(demo_before, demo_after)
    )
    return (
        "규칙을 예시로 알려줄게.\n"
        f"예시: {pairs}\n"
        f"질문: {names[int(query)]} 다음은?\n"
    )


def prompt_from_tokens(
    tokens: Sequence[int], n_states: int = N_STATES,
    *, state_names: Sequence[str] | None = None,
) -> str:
    body = list(tokens)
    if len(body) < 3 or len(body) % 2 != 1:
        raise ValueError("invalid induction token sequence")
    demo_before, demo_after = [], []
    for i in range(0, len(body) - 1, 2):
        demo_before.append(int(body[i]))
        demo_after.append(int(body[i + 1]) - int(n_states))
    query = int(body[-1]) - 2 * int(n_states)
    names = tuple(state_names) if state_names is not None else state_names_for(n_states)
    return make_korean_prompt(demo_before, demo_after, query, state_names=names)


def parse_korean_prompt(
    prompt: str, n_states: int = N_STATES,
    *, state_names: Sequence[str] | None = None,
) -> KoreanInductionPrompt:
    lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
    demo_line = next((ln for ln in lines if ln.startswith("예시")), None)
    query_line = next((ln for ln in lines if ln.startswith("질문")), None)
    if demo_line is None or query_line is None:
        raise ValueError("not a Korean permutation-induction prompt")
    body = demo_line.split(":", 1)[1].strip()
    before, after = [], []
    names = tuple(state_names) if state_names is not None else state_names_for(n_states)
    name_to_id = {name: i for i, name in enumerate(names)}
    for part in body.split(","):
        left, right = [piece.strip() for piece in part.split("→")]
        before.append(name_to_id[left])
        after.append(name_to_id[right])
    question = query_line.split(":", 1)[1].strip()
    q_text = question.split()[0].strip(" ?.!")
    query = name_to_id[q_text]
    return KoreanInductionPrompt(
        prompt=prompt,
        demo_before=tuple(before), demo_after=tuple(after),
        query_state=query, tokens=encode_episode(before, after, query, n_states),
    )


def _local_consistency(
    parsed: KoreanInductionPrompt, answer_id: int, n_states: int | None = None
) -> bool:
    """Check the shown pairs as a partial bijection on the n states.

    This uses only the prompt—not a hidden gold rule table.  The expected
    prompt has n-1 distinct demo inputs.  Outputs must be distinct, and an
    unseen query answer must be the one output not used by the demos.
    """
    if n_states is None:
        n_states = len(parsed.demo_before) + 1
    if len(parsed.demo_before) != n_states - 1:
        return False
    if len(set(parsed.demo_before)) != len(parsed.demo_before):
        return False
    if any(b < 0 or b >= n_states for b in parsed.demo_before):
        return False
    if any(a < 0 or a >= n_states for a in parsed.demo_after):
        return False
    if answer_id < 0 or answer_id >= n_states:
        return False
    if len(set(parsed.demo_after)) != len(parsed.demo_after):
        # Two distinct inputs sharing an output cannot be a permutation.
        return False
    mapping = dict(zip(parsed.demo_before, parsed.demo_after))
    if parsed.query_state in mapping:
        return mapping[parsed.query_state] == answer_id
    # n-1 distinct inputs and outputs ⇒ the unseen query must take the one
    # remaining output.
    return answer_id not in set(parsed.demo_after)


class KoreanPermutationInductionSystem:
    def __init__(self, model: InContextPermutationCore, state_names: Sequence[str] | None = None):
        self.model = model.eval()
        self.n_states = int(model.n_states)
        self.state_names = tuple(state_names) if state_names is not None else state_names_for(self.n_states)

    @classmethod
    def from_checkpoint(cls, path: str) -> "KoreanPermutationInductionSystem":
        model, _cfg = InContextPermutationCore.load(path)
        return cls(model)

    def answer(self, prompt: str) -> KoreanInductionAnswer:
        parsed = parse_korean_prompt(prompt, n_states=self.n_states, state_names=self.state_names)
        tokens = torch.tensor([parsed.tokens], dtype=torch.long)
        with torch.inference_mode():
            logits = self.model(tokens)[0]
        confidence = float(logits.softmax(dim=-1).max())
        answer_id = int(logits.argmax())
        answer = self.state_names[answer_id]
        ok = _local_consistency(parsed, answer_id, self.n_states)
        unit = "네" if self.n_states == 5 else "다섯"
        thought = (
            f"예시 {unit} 쌍으로 미루어 질문 상태 {self.state_names[parsed.query_state]}의 "
            f"다음 상태는 {answer}입니다."
        )
        completion = f"<생각>{thought}</생각><답>{answer}</답>"
        return KoreanInductionAnswer(
            prompt=prompt, tokens=parsed.tokens, answer_id=answer_id,
            answer=answer, thought=thought, completion=completion, ok=ok,
            confidence=confidence,
        )


__all__ = [
    "STATE_NAMES", "N_STATES", "STATE_NAMES_BY_N", "state_names_for",
    "KoreanInductionPrompt", "KoreanInductionAnswer",
    "encode_episode", "make_korean_prompt", "prompt_from_tokens",
    "parse_korean_prompt", "KoreanPermutationInductionSystem",
]
