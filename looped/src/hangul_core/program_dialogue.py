"""E60: Korean dialogue for atomic-program hypothesis induction and promoted tools."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .affine_dialogue import AFFINE_NAMES
from .atomic_program_induction import AtomicProgramInducer
from .dialogue import DialogueTurn
from .program_tool_promotion import ProgramToolPromoter
from .tools import ToolCall


PROGRAM_TASK = "atomic_program_rule"


@dataclass(frozen=True)
class PendingProgramEvidence:
    demo_before: tuple[int, ...]
    demo_after: tuple[int, ...]
    query_state: int


def make_program_prompt(demo_before, demo_after, query_state: int) -> str:
    pairs = ", ".join(
        f"{AFFINE_NAMES[int(b)]}→{AFFINE_NAMES[int(a)]}"
        for b, a in zip(demo_before, demo_after)
    )
    return (
        "원자 규칙을 예시로 알려줄게.\n"
        "상태 수: 7\n"
        f"예시: {pairs}\n"
        f"질문: {AFFINE_NAMES[int(query_state)]} 다음은?\n"
    )


def parse_program_prompt(text: str):
    if "원자 규칙" not in text:
        raise ValueError("not an atomic-program prompt")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    demo_line = next((ln for ln in lines if ln.startswith("예시")), None)
    query_line = next((ln for ln in lines if ln.startswith("질문")), None)
    if demo_line is None or query_line is None or ":" not in demo_line or ":" not in query_line:
        raise ValueError("missing 예시/질문 line")
    name_to_id = {name: i for i, name in enumerate(AFFINE_NAMES)}
    before, after = [], []
    body = demo_line.split(":", 1)[1].strip()
    for part in body.split(","):
        leaves = [p.strip() for p in re.split(r"→|->|=>", part)]
        if len(leaves) != 2:
            raise ValueError("bad atomic-program demo pair")
        before.append(name_to_id[leaves[0]])
        after.append(name_to_id[leaves[1]])
    q_token = query_line.split(":", 1)[1].strip().split()[0].strip(" ?.!")
    query = name_to_id[q_token]
    return tuple(before), tuple(after), query


def looks_like_program_prompt(text: str) -> bool:
    if "원자 규칙" not in text:
        return False
    try:
        parse_program_prompt(text)
    except (ValueError, KeyError):
        return False
    return True


def parse_program_rule_query(text: str):
    """Parse '그/발명한 규칙으로 X 다음은?' → state id."""
    m = re.search(
        r"(?:발명한\s*)?(?:그\s*)?규칙으로\s*([영일이삼사오육])\s*(?:다음|은|는)",
        text,
    )
    if not m:
        return None
    return AFFINE_NAMES.index(m.group(1))


class ProgramInductionDialogue:
    def __init__(self, tools):
        self.tools = tools
        self.inducer = AtomicProgramInducer(max_depth=3)
        self.promoter = ProgramToolPromoter(tools, self.inducer.atoms)
        self.pending: PendingProgramEvidence | None = None
        self.last_answer: str | None = None
        self.last_thought: str | None = None
        self.last_prompt: str | None = None
        self.last_probe_state: int | None = None
        self.last_promoted_name: str | None = None
        self.last_candidate_count: int | None = None
        self.last_tool_call = None
        self.last_tool_result = None
        self.tool_events: list[dict] = []
        self._name_by_values: dict[tuple[int, ...], str] = {}

    def _help(self) -> str:
        return (
            "원자 연산(덧셈·곱셈·제곱·조건분기)의 짧은 프로그램 가설을 예시로 추론합니다.\n"
            "원자 규칙을 예시로 알려줄게.\n상태 수: 7\n"
            "예시: 영→영, 일→일\n질문: 이 다음은?\n"
            "후보 가설이 갈리면 판별 질문을 하고, 관찰 상태→상태로 답합니다. "
            "함수까지 유일해지면 임시 도구 induced_rule_N으로 승격하며, "
            "'그 규칙으로 이 다음은?'으로 후속 도구 호출을 합니다."
        )

    def _solve_turn(self, before, after, query: int) -> DialogueTurn:
        before = tuple(int(x) for x in before)
        after = tuple(int(y) for y in after)
        self.last_promoted_name = None
        cands = self.inducer.consistent(before, after)
        self.last_prompt = None
        if not cands:
            self.pending = None
            self.last_answer = self.last_thought = None
            self.last_candidate_count = 0
            return DialogueTurn(
                "program_inconsistent",
                "예시들이 원자 연산 프로그램 가설과 맞지 않아 확정할 수 없습니다. 지금은 모르겠습니다.",
                task=PROGRAM_TASK, answer=None, ok=False,
            )
        self.last_candidate_count = len(cands)
        answers = self.inducer.candidate_answers(cands, query)
        if len(answers) == 1:
            ans = int(answers[0])
            unique = len(cands) == 1
            if unique:
                h = cands[0]
                name = self._name_by_values.get(h.values)
                if name is None:
                    name = self.promoter.promote(h)
                    self._name_by_values[h.values] = name
                    self.tool_events.append({
                        "kind": "program_promotion", "name": name,
                        "program": list(h.program), "n_candidates": 1,
                    })
                self.last_promoted_name = name
                thought = (
                    f"원자 연산 프로그램 가설 중 유일하게 남은 프로그램은 "
                    f"{list(h.program)}이며, 질문 상태 {AFFINE_NAMES[query]}의 답은 "
                    f"{AFFINE_NAMES[ans]}입니다. 임시 도구 `{name}`으로 승격했습니다."
                )
            else:
                self.last_promoted_name = None
                thought = (
                    f"생존 프로그램 가설 {len(cands)}개가 질문 상태 "
                    f"{AFFINE_NAMES[query]}의 답에는 모두 동의합니다: {AFFINE_NAMES[ans]}."
                )
            self.pending = None
            self.last_answer, self.last_thought = AFFINE_NAMES[ans], thought
            return DialogueTurn(
                "program_solved", f"<생각>{thought}</생각><답>{AFFINE_NAMES[ans]}</답>",
                task=PROGRAM_TASK, answer=AFFINE_NAMES[ans],
                thought=thought, ok=True,
            )
        probe = self.inducer.choose_query(cands, set(before), query, "active")
        if probe is None:
            self.pending = None
            self.last_answer = None
            self.last_thought = f"생존 가설 {len(cands)}개가 질문 답에서 갈립니다."
            return DialogueTurn(
                "program_abstain",
                f"생존 프로그램 가설 {len(cands)}개가 질문 답에서 갈리지만 "
                "질문 상태를 제외한 추가 판별 상태가 없습니다. 지금은 모르겠습니다.",
                task=PROGRAM_TASK, answer=None, thought=self.last_thought, ok=False,
            )
        self.pending = PendingProgramEvidence(before, after, query)
        self.last_probe_state = int(probe)
        self.last_answer = self.last_thought = None
        self.tool_events.append({
            "kind": "program_query_proposal", "probe_state": int(probe),
            "n_candidates": len(cands), "answer_candidates": list(answers),
        })
        choices = " / ".join(AFFINE_NAMES[a] for a in answers[:7])
        reply = (
            f"원자 프로그램 가설 {len(cands)}개가 남아 질문 답이 갈립니다. "
            f"가능한 답은 {choices}입니다. 예를 들어 "
            f"'{AFFINE_NAMES[probe]} 다음에는 무엇이 되는지'를 알려주세요."
        )
        return DialogueTurn(
            "program_ambiguous", reply, task=PROGRAM_TASK,
            answer=None, ok=None, pending_partial=True,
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

    def _apply_promoted_tool(self, x: int) -> DialogueTurn:
        name = self.last_promoted_name
        if name is None:
            return DialogueTurn("no_promoted_rule", "아직 승격된 발명 규칙이 없습니다. 지금은 모르겠습니다.")
        call = ToolCall(name, {"x": int(x)})
        result = self.tools.call(call)
        self.last_tool_call = call
        self.last_tool_result = result
        self.tool_events.append({
            "kind": "induced_rule_application", "call": call.to_dict(),
            "result_ok": result.ok, "output": result.output,
            "error": result.error, "next_intent": "induced_rule_applied",
        })
        if not result.ok or result.output is None:
            return DialogueTurn(
                "induced_rule_tool_failed",
                f"발명 규칙 도구 `{name}` 호출이 실패했습니다. 지금은 모르겠습니다. "
                f"오류: {result.error}",
                task=PROGRAM_TASK, answer=None, ok=False,
            )
        answer = AFFINE_NAMES[int(result.output)]
        thought = (
            f"발명 규칙 도구 `{name}`을 호출해 {AFFINE_NAMES[x]} 다음은 "
            f"{answer}임을 계산했습니다."
        )
        self.last_thought = thought
        self.last_answer = answer
        return DialogueTurn(
            "induced_rule_applied", f"<생각>{thought}</생각><답>{answer}</답>",
            task=PROGRAM_TASK, answer=answer, thought=thought, ok=True,
        )

    def handle(self, message: str) -> DialogueTurn:
        text = (message or "").strip()
        self.last_tool_call = None
        self.last_tool_result = None
        if not text:
            return DialogueTurn("empty", "한국어 메시지를 보내주세요. '도와줘'로 형식을 볼 수 있습니다.")
        if any(w in text for w in ("초기화", "리셋")):
            for name in list(self.promoter.promoted):
                self.promoter.demote(name)
            self._name_by_values.clear()
            self.pending = None
            self.last_answer = self.last_thought = self.last_prompt = None
            self.last_promoted_name = None
            self.tool_events = []
            return DialogueTurn("reset", "원자 규칙 대화 문맥을 초기화했습니다.")
        if any(w in text for w in ("도와줘", "도움", "형식 알려")):
            return DialogueTurn("help", self._help())
        if self.pending is not None:
            demo = self._parse_followup(text)
            if demo is not None:
                p = self.pending
                before = p.demo_before + (demo[0],)
                after = p.demo_after + (demo[1],)
                if not self.inducer.consistent(before, after):
                    return DialogueTurn(
                        "program_inconsistent",
                        "추가하신 예시가 현재 후보 규칙과 맞지 않습니다. 이전 예시들은 그대로 기억하고 있습니다. "
                        "예시를 다시 확인해 주세요.",
                        task=PROGRAM_TASK, ok=False, pending_partial=True,
                    )
                return self._solve_turn(before, after, p.query_state)
        x = parse_program_rule_query(text)
        if x is not None:
            return self._apply_promoted_tool(x)
        if any(w in text for w in ("왜", "어떻게 알았", "근거")) and self.last_thought:
            return DialogueTurn(
                "explain", f"생각: {self.last_thought}\n답: {self.last_answer}",
                task=PROGRAM_TASK, answer=self.last_answer,
                thought=self.last_thought, ok=True,
            )
        if "답만" in text and self.last_answer is not None:
            return DialogueTurn(
                "repeat_answer", self.last_answer, task=PROGRAM_TASK,
                answer=self.last_answer, thought=self.last_thought, ok=True,
            )
        if looks_like_program_prompt(text):
            before, after, query = parse_program_prompt(text)
            return self._solve_turn(before, after, query)
        return DialogueTurn(
            "unsupported",
            "이 관리자는 원자 연산 프로그램 규칙 추론만 합니다. '도와줘'로 형식을 확인해 주세요.",
        )


__all__ = [
    "PROGRAM_TASK", "PendingProgramEvidence", "make_program_prompt",
    "parse_program_prompt", "looks_like_program_prompt",
    "parse_program_rule_query", "ProgramInductionDialogue",
]
