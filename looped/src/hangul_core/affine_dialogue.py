"""E47: Korean dialogue for affine (f(x)=a*x+b mod7) rule induction with evidence probes."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .affine_evidence import affine_candidates, affine_probe_state
from .dialogue import DialogueTurn
from .tools import ToolSelector


AFFINE_NAMES = ("영", "일", "이", "삼", "사", "오", "육")
AFFINE_TASK = "korean_affine_induction"


@dataclass(frozen=True)
class PendingAffineEvidence:
    demo_before: tuple[int, ...]
    demo_after: tuple[int, ...]
    query_state: int


def make_affine_prompt(demo_before, demo_after, query_state: int) -> str:
    pairs = ", ".join(
        f"{AFFINE_NAMES[int(b)]}→{AFFINE_NAMES[int(a)]}"
        for b, a in zip(demo_before, demo_after)
    )
    return (
        "일차 규칙을 예시로 알려줄게.\n"
        "상태 수: 7\n"
        f"예시: {pairs}\n"
        f"질문: {AFFINE_NAMES[int(query_state)]} 다음은?\n"
    )


def parse_affine_prompt(text: str):
    if "일차 규칙" not in text:
        raise ValueError("not a Korean affine induction prompt")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    demo_line = next((ln for ln in lines if ln.startswith("예시")), None)
    query_line = next((ln for ln in lines if ln.startswith("질문")), None)
    if demo_line is None or query_line is None or ":" not in demo_line or ":" not in query_line:
        raise ValueError("missing 예시/질문 line")
    name_to_id = {name: i for i, name in enumerate(AFFINE_NAMES)}
    body = demo_line.split(":", 1)[1].strip()
    before, after = [], []
    if body:
        for part in body.split(","):
            leaves = [p.strip() for p in re.split(r"→|->|=>", part)]
            if len(leaves) != 2:
                raise ValueError("bad affine demo pair")
            before.append(name_to_id[leaves[0]])
            after.append(name_to_id[leaves[1]])
    q_token = query_line.split(":", 1)[1].strip().split()[0].strip(" ?.!")
    query = name_to_id[q_token]
    return tuple(before), tuple(after), query


def looks_like_affine_prompt(text: str) -> bool:
    if "일차 규칙" not in text:
        return False
    try:
        parse_affine_prompt(text)
    except (ValueError, KeyError):
        return False
    return True


class AffineInductionDialogue:
    def __init__(self, tools=None):
        self.pending: PendingAffineEvidence | None = None
        self.last_answer: str | None = None
        self.last_thought: str | None = None
        self.last_prompt: str | None = None
        self.tools = tools
        self.last_tool_call = None
        self.last_tool_result = None
        self.tool_events: list[dict] = []

    @staticmethod
    def _candidate_text(candidates) -> str:
        a, b = candidates[0]
        return f"f(x)=({a}·x+{b}) mod 7"

    def _analysis_text(self, before, after, query):
        if self.tools is not None:
            call = ToolSelector.select(
                "affine_partial", demo_before=list(before), demo_after=list(after), query=query
            )
            result = self.tools.call(call)
            self.last_tool_call = call
            self.last_tool_result = result
            self.tool_events.append({
                "kind": "affine_partial", "call": call.to_dict(),
                "result_ok": result.ok, "output": result.output,
                "details": result.details if result.ok else {"error": result.error},
            })
            if not result.ok:
                return [], []
            details = result.details
            return (
                [tuple(f) for f in details.get("candidate_functions", [])],
                tuple(details.get("answer_candidates", [])),
            )
        cands = affine_candidates(before, after, 7)
        answers = sorted({(a * query + b) % 7 for a, b in cands})
        return cands, answers

    def _turn(self, before, after, query, prompt: str) -> DialogueTurn:
        cands, answers = self._analysis_text(before, after, query)
        if not cands:
            self.pending = None
            self.last_answer = None
            self.last_thought = None
            return DialogueTurn(
                "affine_inconsistent",
                "예시들이 하나의 일차함수 f(x)=a·x+b mod 7과 맞지 않아 확정할 수 없습니다. "
                "예시를 다시 확인해 주세요. 지금은 모르겠습니다.",
                task=AFFINE_TASK, ok=False,
            )
        if len(answers) > 1:
            self.pending = PendingAffineEvidence(tuple(before), tuple(after), query)
            self.last_answer = None
            self.last_thought = None
            choices = " / ".join(AFFINE_NAMES[a] for a in answers)
            probe = affine_probe_state(before, query, 7)
            reply = (
                f"예시만으로는 질문의 답을 하나로 정할 수 없습니다. 가능한 답은 {choices}입니다. "
                f"예를 들어 '{AFFINE_NAMES[probe]} 다음에는 무엇이 되는지'를 알려주세요."
            )
            return DialogueTurn(
                "affine_ambiguous", reply, task=AFFINE_TASK,
                ok=None, pending_partial=True,
            )
        self.pending = None
        ans = answers[0]
        if len(cands) == 1:
            thought = (f"예시를 모두 만족하는 일차함수는 {self._candidate_text(cands)} 하나이며, "
                       f"질문 상태 {AFFINE_NAMES[query]}의 답은 {AFFINE_NAMES[ans]}입니다.")
        else:
            thought = f"예시에 있는 질문 상태 {AFFINE_NAMES[query]}의 답은 {AFFINE_NAMES[ans]}입니다."
        self.last_answer = AFFINE_NAMES[ans]
        self.last_thought = thought
        self.last_prompt = prompt
        reply = f"<생각>{thought}</생각><답>{AFFINE_NAMES[ans]}</답>"
        return DialogueTurn(
            "affine_solved", reply, task=AFFINE_TASK,
            answer=AFFINE_NAMES[ans], thought=thought, ok=True,
        )

    def _parse_followup(self, text: str):
        body = re.sub(r"^(?:추가\s*)?예시\s*\d*\s*[:：]\s*", "", text.strip())
        if "→" not in body:
            return None
        left, right = [p.strip(" .,!?\n\t") for p in body.split("→", 1)]
        name_to_id = {name: i for i, name in enumerate(AFFINE_NAMES)}
        try:
            return name_to_id[left], name_to_id[right]
        except KeyError:
            return None

    def _help(self) -> str:
        return (
            "일차 규칙 f(x)=a·x+b mod7을 예시로 추론합니다.\n"
            "일차 규칙을 예시로 알려줄게.\n상태 수: 7\n"
            "예시: 일→삼, 사→오\n질문: 이 다음은?\n"
            "예시가 1개면 후보 답과 추가 예시 질문을, 2개 이상이면 확정 답을 냅니다. "
            "'왜?', '답만', '초기화'를 지원합니다."
        )

    def handle(self, message: str) -> DialogueTurn:
        text = (message or "").strip()
        self.last_tool_call = None
        self.last_tool_result = None
        if not text:
            return DialogueTurn("empty", "한국어 메시지를 보내주세요. '도와줘'로 형식을 볼 수 있습니다.")
        if any(w in text for w in ("초기화", "리셋")):
            self.pending = None
            self.last_answer = self.last_thought = self.last_prompt = None
            self.tool_events = []
            return DialogueTurn("reset", "일차 규칙 대화 문맥을 초기화했습니다.")
        if any(w in text for w in ("도와줘", "도움", "형식 알려")):
            return DialogueTurn("help", self._help())
        if self.pending is not None:
            demo = self._parse_followup(text)
            if demo is not None:
                p = self.pending
                n_before = p.demo_before + (demo[0],)
                n_after = p.demo_after + (demo[1],)
                cands, answers = self._analysis_text(n_before, n_after, p.query_state)
                if not cands:
                    # Reject the conflicting follow-up but keep prior pending context.
                    return DialogueTurn(
                        "affine_inconsistent",
                        "추가하신 예시가 현재 후보와 맞지 않습니다. 이전 예시들은 그대로 기억하고 있습니다. "
                        "예시를 다시 확인해 주세요.",
                        task=AFFINE_TASK, ok=False, pending_partial=True,
                    )
                return self._turn(n_before, n_after, p.query_state, text)
        if any(w in text for w in ("왜", "어떻게 알았", "근거")) and self.last_thought:
            return DialogueTurn(
                "explain", f"생각: {self.last_thought}\n답: {self.last_answer}",
                task=AFFINE_TASK, answer=self.last_answer,
                thought=self.last_thought, ok=True,
            )
        if "답만" in text and self.last_answer is not None:
            return DialogueTurn(
                "repeat_answer", self.last_answer, task=AFFINE_TASK,
                answer=self.last_answer, thought=self.last_thought, ok=True,
            )
        if looks_like_affine_prompt(text):
            before, after, query = parse_affine_prompt(text)
            return self._turn(before, after, query, text)
        return DialogueTurn(
            "unsupported",
            "이 관리자는 일차 규칙(f(x)=a·x+b mod7) 예시 추론만 합니다. '도와줘'로 형식을 확인해 주세요.",
        )


__all__ = [
    "AFFINE_NAMES", "AFFINE_TASK", "PendingAffineEvidence",
    "make_affine_prompt", "parse_affine_prompt", "looks_like_affine_prompt",
    "AffineInductionDialogue",
]
