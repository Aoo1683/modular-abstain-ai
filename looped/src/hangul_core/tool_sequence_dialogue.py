"""E62: Korean dialogue for short tool-sequence composition + active probes."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .affine_dialogue import AFFINE_NAMES
from .dialogue import DialogueTurn
from .tool_sequence_composer import (
    TOOL_NAMES,
    ToolSequenceComposer,
    build_unary_tool_registry,
)


SEQ_TASK = "tool_sequence_rule"


@dataclass(frozen=True)
class PendingSequenceEvidence:
    demo_before: tuple[int, ...]
    demo_after: tuple[int, ...]
    query_state: int


def make_sequence_prompt(demo_before, demo_after, query_state: int) -> str:
    pairs = ", ".join(
        f"{AFFINE_NAMES[int(b)]}→{AFFINE_NAMES[int(a)]}"
        for b, a in zip(demo_before, demo_after)
    )
    return (
        "도구 조합 규칙을 예시로 알려줄게.\n"
        "상태 수: 7\n"
        f"예시: {pairs}\n"
        f"질문: {AFFINE_NAMES[int(query_state)]} 다음은?\n"
    )


def parse_sequence_prompt(text: str):
    if "도구 조합 규칙" not in text:
        raise ValueError("not a tool-sequence prompt")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    demo_line = next((ln for ln in lines if ln.startswith("예시")), None)
    query_line = next((ln for ln in lines if ln.startswith("질문")), None)
    if demo_line is None or query_line is None or ":" not in demo_line or ":" not in query_line:
        raise ValueError("missing 예시/질문 line")
    name_to_id = {name: i for i, name in enumerate(AFFINE_NAMES)}
    before, after = [], []
    for part in demo_line.split(":", 1)[1].strip().split(","):
        leaves = [p.strip() for p in re.split(r"→|->|=>", part)]
        if len(leaves) != 2:
            raise ValueError("bad tool-sequence demo pair")
        before.append(name_to_id[leaves[0]])
        after.append(name_to_id[leaves[1]])
    q_token = query_line.split(":", 1)[1].strip().split()[0].strip(" ?.!")
    return tuple(before), tuple(after), name_to_id[q_token]


def looks_like_sequence_prompt(text: str) -> bool:
    if "도구 조합 규칙" not in text:
        return False
    try:
        parse_sequence_prompt(text)
    except (ValueError, KeyError):
        return False
    return True


class ToolSequenceDialogue:
    def __init__(self, registry=None, tool_names=TOOL_NAMES, max_depth: int = 3):
        self.registry = build_unary_tool_registry() if registry is None else registry
        self.tool_names = tuple(tool_names)
        self.composer = ToolSequenceComposer(self.registry, self.tool_names, max_depth=max_depth)
        self.pending: PendingSequenceEvidence | None = None
        self.last_answer: str | None = None
        self.last_thought: str | None = None
        self.last_probe_state: int | None = None
        self.last_calls: int | None = None
        self.last_consistent_plans: tuple = ()
        self.tool_events: list[dict] = []

    def _help(self) -> str:
        return (
            "도구 조합 규칙: 5개 unary 도구를 길이1→3 시퀀스로 조합·검증합니다.\n"
            "도구 조합 규칙을 예시로 알려줄게.\n상태 수: 7\n"
            "예시: 영→영, 일→일, 이→이\n질문: 삼 다음은?\n"
            "일치하는 도구 시퀀스의 질문 답이 하나면 답하고, 갈리면 판별 상태를 "
            "추가 질문합니다. 불확실/모순은 답하지 않습니다."
        )

    def _plan_value(self, plan, x: int) -> int:
        return int(self.composer._apply_naive(plan, (x,))[0])

    def _choose_probe(self, plans, observed, query: int):
        best_x = None
        best_score = None
        for x in range(7):
            if x in observed or x == query:
                continue
            # After observing x, how many distinct query answers remain in each bucket?
            buckets: dict[int, set[int]] = {}
            for plan in plans:
                y = self._plan_value(plan, x)
                buckets.setdefault(y, set()).add(self._plan_value(plan, query))
            score = sum(len(v) * len(v) for v in buckets.values())
            if best_score is None or score < best_score:
                best_x, best_score = x, score
        return best_x

    def _solve_turn(self, before, after, query: int) -> DialogueTurn:
        before = tuple(int(x) for x in before)
        after = tuple(int(y) for y in after)
        res = self.composer.solve(before, after, query, mode="memo")
        self.last_consistent_plans = res.consistent_plans
        self.last_calls = res.calls
        self.tool_events.append({
            "kind": "tool_sequence_solve", "n_survivors": len(res.consistent_plans),
            "answer_candidates": list(res.answer_candidates), "calls": res.calls,
        })
        if not res.consistent_plans:
            self.pending = None
            self.last_answer = self.last_thought = None
            return DialogueTurn(
                "tool_sequence_inconsistent",
                "예시들과 맞는 도구 시퀀스 후보가 없습니다. 지금은 모르겠습니다.",
                task=SEQ_TASK, answer=None, ok=False,
            )
        if res.answer is not None:
            ans = int(res.answer)
            thought = (
                f"예시를 모두 만족하는 도구 시퀀스 {len(res.consistent_plans)}개가 "
                f"질문 답 {AFFINE_NAMES[ans]}에 동의합니다."
            )
            self.pending = None
            self.last_answer, self.last_thought = AFFINE_NAMES[ans], thought
            return DialogueTurn(
                "tool_sequence_solved",
                f"<생각>{thought}</생각><답>{AFFINE_NAMES[ans]}</답>",
                task=SEQ_TASK, answer=AFFINE_NAMES[ans], thought=thought, ok=True,
            )
        probe = self._choose_probe(res.consistent_plans, set(before), query)
        if probe is None:
            self.pending = None
            self.last_answer = None
            self.last_thought = "일치하는 도구 시퀀스가 질문 답에서 갈립니다."
            return DialogueTurn(
                "tool_sequence_abstain",
                "도구 시퀀스 후보들이 질문 답에서 갈리지만 질문 아닌 판별 상태가 없습니다. "
                "지금은 모르겠습니다.",
                task=SEQ_TASK, answer=None, ok=False,
            )
        self.pending = PendingSequenceEvidence(before, after, query)
        self.last_probe_state = int(probe)
        self.last_answer = self.last_thought = None
        self.tool_events.append({
            "kind": "tool_sequence_probe_proposal", "probe_state": int(probe),
            "n_survivors": len(res.consistent_plans),
            "answer_candidates": list(res.answer_candidates),
        })
        choices = " / ".join(AFFINE_NAMES[a] for a in res.answer_candidates)
        return DialogueTurn(
            "tool_sequence_ambiguous",
            f"도구 시퀀스 가설 {len(res.consistent_plans)}개가 질문 답에서 갈립니다. "
            f"가능한 답은 {choices}입니다. 예를 들어 "
            f"'{AFFINE_NAMES[probe]} 다음에는 무엇이 되는지'를 알려주세요.",
            task=SEQ_TASK, answer=None, ok=None, pending_partial=True,
        )

    def _parse_followup(self, text: str):
        body = re.sub(r"^(?:추가\s*)?예시\s*\d*\s*[:：]\s*", "", text.strip())
        if "→" not in body:
            return None
        left, right = [p.strip(" .,!?\n\t") for p in body.split("→", 1)]
        try:
            return AFFINE_NAMES.index(left), AFFINE_NAMES.index(right)
        except ValueError:
            return None

    def handle(self, message: str) -> DialogueTurn:
        text = (message or "").strip()
        if not text:
            return DialogueTurn("empty", "한국어 메시지를 보내주세요. '도와줘'로 형식을 볼 수 있습니다.")
        if any(w in text for w in ("초기화", "리셋")):
            self.pending = None
            self.last_answer = self.last_thought = None
            self.tool_events = []
            return DialogueTurn("reset", "도구 조합 규칙 대화 문맥을 초기화했습니다.")
        if any(w in text for w in ("도와줘", "도움", "형식 알려")):
            return DialogueTurn("help", self._help())
        if self.pending is not None:
            demo = self._parse_followup(text)
            if demo is not None:
                p = self.pending
                before = p.demo_before + (demo[0],)
                after = p.demo_after + (demo[1],)
                # Reject a contradiction but keep the old pending evidence.
                probe = self.composer.solve(before, after, p.query_state, mode="memo")
                if not probe.consistent_plans:
                    return DialogueTurn(
                        "tool_sequence_inconsistent",
                        "추가하신 예시가 현재 후보 시퀀스와 맞지 않습니다. 이전 예시들은 그대로 기억하고 있습니다. "
                        "예시를 다시 확인해 주세요.",
                        task=SEQ_TASK, ok=False, pending_partial=True,
                    )
                return self._solve_turn(before, after, p.query_state)
        if any(w in text for w in ("왜", "어떻게 알았", "근거")) and self.last_thought:
            return DialogueTurn(
                "explain", f"생각: {self.last_thought}\n답: {self.last_answer}",
                task=SEQ_TASK, answer=self.last_answer,
                thought=self.last_thought, ok=True,
            )
        if "답만" in text and self.last_answer is not None:
            return DialogueTurn(
                "repeat_answer", self.last_answer, task=SEQ_TASK,
                answer=self.last_answer, thought=self.last_thought, ok=True,
            )
        if looks_like_sequence_prompt(text):
            before, after, query = parse_sequence_prompt(text)
            return self._solve_turn(before, after, query)
        return DialogueTurn(
            "unsupported",
            "이 관리자는 도구 조합 규칙 대화만 합니다. '도와줘'로 형식을 확인해 주세요.",
        )


__all__ = [
    "SEQ_TASK", "PendingSequenceEvidence", "make_sequence_prompt",
    "parse_sequence_prompt", "looks_like_sequence_prompt", "ToolSequenceDialogue",
]
