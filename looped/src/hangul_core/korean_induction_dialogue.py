"""Small Korean dialogue manager for E31 permutation-induction conversations."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from .dialogue import DialogueTurn
from .korean_permutation_induction import (
    encode_episode,
    make_korean_prompt,
    KoreanInductionAnswer,
    KoreanPermutationInductionSystem,
    state_names_for,
)
from .korean_permutation_paraphrase import (
    looks_like_korean_permutation_prompt,
    parse_flexible_korean_prompt,
)
from .permutation_evidence import (
    add_demo,
    analyze_partial_permutation,
    render_partial_status,
)
from .tools import ToolSelector


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_N5 = "results/hangul_core/e23_permutation_induction_n5/seed0.pt"
DEFAULT_N6 = "results/hangul_core/e25_permutation_induction_n6/seed0.pt"


@dataclass(frozen=True)
class PartialInductionContext:
    n: int
    demo_before: tuple[int, ...]
    demo_after: tuple[int, ...]
    query_state: int


class KoreanInductionDialogue:
    """Stateful Korean prompt → thought/answer dialogue for n=5 and n=6 permutations."""

    def __init__(self, systems: dict[int, KoreanPermutationInductionSystem], tools=None):
        self.systems = dict(systems)
        self.tools = tools
        self.last: KoreanInductionAnswer | None = None
        self.last_task: str | None = None
        self.pending_partial: PartialInductionContext | None = None
        self.history: list[dict[str, str]] = []
        self.last_tool_call = None
        self.last_tool_result = None
        self.tool_events: list[dict] = []

    @classmethod
    def from_checkpoints(
        cls, n5_path: str | Path = ROOT / DEFAULT_N5,
        n6_path: str | Path = ROOT / DEFAULT_N6,
        tools=None,
    ) -> "KoreanInductionDialogue":
        return cls({
            5: KoreanPermutationInductionSystem.from_checkpoint(str(n5_path)),
            6: KoreanPermutationInductionSystem.from_checkpoint(str(n6_path)),
        }, tools=tools)

    def _partial_status(self, n, demo_before, demo_after, query: int):
        if self.tools is None:
            return analyze_partial_permutation(demo_before, demo_after, query, n)
        call = ToolSelector.select(
            "permutation_partial", n_states=n,
            demo_before=list(demo_before), demo_after=list(demo_after), query=query,
        )
        result = self.tools.call(call)
        self.last_tool_call = call
        self.last_tool_result = result
        self.tool_events.append({
            "kind": "permutation_partial", "call": call.to_dict(),
            "result_ok": result.ok, "output": result.output,
            "details": result.details if result.ok else {"error": result.error},
        })
        details = result.details if result.ok else {}
        # render_partial_status / _partial_answer only need these fields.
        return SimpleNamespace(
            n_states=n, status=details.get("status", "inconsistent"),
            n_candidates=int(details.get("n_candidates", 0)),
            candidate_answers=tuple(details.get("answer_candidates", ())),
            probe_state=details.get("probe_state"),
        )

    @staticmethod
    def _has_any(text: str, words) -> bool:
        return any(word in text for word in words)

    def _help(self) -> str:
        return (
            "한국어 예시로 숨은 순열 규칙을 추론합니다.\n"
            "형식:\n"
            "규칙을 예시로 알려줄게.\n"
            "예시: 빨강→파랑, 파랑→노랑, 노랑→초록, 초록→보라\n"
            "질문: 보라 다음은?\n"
            "이어서 '왜?', '답만', '다시 풀어줘', '초기화'를 말할 수 있습니다.\n"
            "n=5는 빨강·파랑·노랑·초록·보라, n=6은 하양이 추가됩니다."
            " 예시가 부족하면 첫 줄에 '상태 수: 5' 또는 '상태 수: 6'을 적어 주세요. "
            "후보 답과 추가 예시 질문을 이어서 처리합니다."
        )

    @staticmethod
    def _infer_n(text: str) -> int | None:
        explicit = re.search(r"상태\s*수\s*[:：]?\s*(\d+)", text)
        if explicit:
            return int(explicit.group(1))
        demo_line = next((line for line in text.splitlines() if line.strip().startswith("예시")), None)
        if demo_line is None or ":" not in demo_line:
            return None
        body = demo_line.split(":", 1)[1]
        return body.count(",") + 2

    def _parse_followup_demo(self, text: str, n: int):
        names = state_names_for(n)
        name_to_id = {name: i for i, name in enumerate(names)}
        body = text.strip()
        body = re.sub(r"^(?:추가\s*)?예시\s*\d*\s*[:：]\s*", "", body)
        if "→" not in body:
            return None
        left, right = body.split("→", 1)
        left = left.strip(" .,!?\n\t")
        right = right.strip(" .,!?\n\t")
        try:
            return name_to_id[left], name_to_id[right]
        except KeyError:
            return None

    def _partial_answer(
        self, n: int, demo_before, demo_after, query: int,
        *, ignore_old_pending: bool = False,
    ) -> DialogueTurn:
        names = state_names_for(n)
        task = f"korean_permutation_induction_n{n}"
        st = self._partial_status(n, demo_before, demo_after, query)
        self.last_task = task
        if st.status == "inconsistent":
            if not ignore_old_pending:
                # Rejected follow-up: keep the old pending evidence untouched.
                return DialogueTurn(
                    "permutation_inconsistent",
                    "추가하신 예시가 현재 후보 규칙과 맞지 않습니다. 이전 예시들은 그대로 기억하고 있습니다. "
                    "예시를 다시 확인해 주세요.",
                    task=task, ok=False, pending_partial=self.pending_partial is not None,
                )
            self.pending_partial = None
            self.last = None
            return DialogueTurn(
                "permutation_inconsistent", render_partial_status(st, names),
                task=task, ok=False,
            )
        if st.status == "ambiguous":
            self.pending_partial = PartialInductionContext(
                n, tuple(demo_before), tuple(demo_after), query
            )
            self.last = None
            return DialogueTurn(
                "permutation_ambiguous", render_partial_status(st, names),
                task=task, ok=None, pending_partial=True,
            )
        # Decided: the query is fixed even if the whole permutation is not.
        self.pending_partial = None
        answer_id = int(st.candidate_answers[0])
        answer = names[answer_id]
        thought = (
            f"주어진 예시와 순열 구조로 질문 상태 {names[query]}의 "
            f"다음 상태는 {answer}입니다."
        )
        completion = f"<생각>{thought}</생각><답>{answer}</답>"
        prompt = "상태 수: " + str(n) + "\n" + make_korean_prompt(
            demo_before, demo_after, query, state_names=names
        )
        ans = KoreanInductionAnswer(
            prompt=prompt, tokens=encode_episode(demo_before, demo_after, query, n),
            answer_id=answer_id, answer=answer, thought=thought,
            completion=completion, ok=True, confidence=1.0,
        )
        self.last = ans
        return DialogueTurn(
            "permutation_solved", completion, task=task,
            answer=answer, thought=thought, ok=True,
        )

    def _answer_prompt(self, text: str) -> DialogueTurn:
        try:
            n, parsed = parse_flexible_korean_prompt(text)
        except ValueError as exc:
            return DialogueTurn(
                "parse_error",
                f"한국어 예시/질문 형식을 해석하지 못했습니다: {exc}",
            )
        if n not in self.systems:
            return DialogueTurn(
                "parse_error",
                f"이 대화 관리자는 n=5·n=6만 지원합니다. 읽은 상태 수는 {n}입니다.",
            )
        k = len(parsed.demo_before)
        self.pending_partial = None
        if k < n - 1:
            return self._partial_answer(
                n, parsed.demo_before, parsed.demo_after, parsed.query_state,
                ignore_old_pending=True,
            )
        if k != n - 1:
            self.last_task = f"korean_permutation_induction_n{n}"
            self.last = None
            return DialogueTurn(
                "parse_error",
                f"예시가 너무 많습니다. n={n}에서는 최대 {n - 1}쌍이 필요합니다.",
            )
        # Normalize any paraphrased surface to the fixed template the neural
        # Korean wrapper was trained/evaluated on.
        canonical = make_korean_prompt(
            parsed.demo_before, parsed.demo_after, parsed.query_state,
            state_names=state_names_for(n),
        )
        try:
            ans = self.systems[n].answer(canonical)
        except (KeyError, ValueError) as exc:
            return DialogueTurn(
                "parse_error",
                f"한국어 예시/질문 형식을 해석하지 못했습니다: {exc}",
            )
        self.last_task = f"korean_permutation_induction_n{n}"
        if self.tools is not None:
            # The neural answer is the primary path for full evidence, but the
            # n-1 pairs are also enough for exact candidate verification.
            st = self._partial_status(
                n, parsed.demo_before, parsed.demo_after, parsed.query_state
            )
            if st.status == "inconsistent":
                self.last = None
                return DialogueTurn(
                    "permutation_inconsistent", render_partial_status(st, state_names_for(n)),
                    task=self.last_task, ok=False,
                )
            if st.status == "ambiguous" or not ans.ok:
                # Fall back to exact candidate reasoning / probe request.
                return self._partial_answer(
                    n, parsed.demo_before, parsed.demo_after, parsed.query_state,
                    ignore_old_pending=True,
                )
            exact_id = int(st.candidate_answers[0])
            if exact_id != ans.answer_id:
                # Do not repeat a neural answer contradicted by exact evidence.
                return self._partial_answer(
                    n, parsed.demo_before, parsed.demo_after, parsed.query_state,
                    ignore_old_pending=True,
                )
        if not ans.ok:
            self.last = None
            return DialogueTurn(
                "permutation_inconsistent",
                "예시와 추론 결과가 국소적으로 일관되지 않습니다. "
                "예시를 다시 확인해 주세요. 확정된 답을 내지 않겠습니다.",
                task=self.last_task, ok=False,
            )
        self.last = ans
        return DialogueTurn(
            "permutation_solved", ans.completion, task=self.last_task,
            answer=ans.answer, thought=ans.thought, ok=True,
        )

    def _handle(self, text: str) -> DialogueTurn:
        self.last_tool_call = None
        self.last_tool_result = None
        if not text:
            return DialogueTurn("empty", "한국어 메시지를 보내주세요. '도와줘'로 형식을 볼 수 있습니다.")
        if self._has_any(text, ("초기화", "리셋")):
            self.last = self.last_task = None
            self.pending_partial = None
            self.tool_events = []
            return DialogueTurn("reset", "추론 문맥을 초기화했습니다. 새 예시·질문을 보내주세요.")
        if self._has_any(text, ("도와줘", "도움", "형식 알려")):
            return DialogueTurn("help", self._help())
        if self.pending_partial is not None:
            ctx = self.pending_partial
            demo = self._parse_followup_demo(text, ctx.n)
            if demo is not None:
                before, after = add_demo(ctx.demo_before, ctx.demo_after, demo[0], demo[1])
                st = self._partial_status(ctx.n, before, after, ctx.query_state)
                if st.status == "inconsistent":
                    return self._partial_answer(
                        ctx.n, before, after, ctx.query_state, ignore_old_pending=False
                    )
                return self._partial_answer(ctx.n, before, after, ctx.query_state)
            if self._has_any(text, ("왜", "어떻게 알았", "근거")):
                st = self._partial_status(
                    ctx.n, ctx.demo_before, ctx.demo_after, ctx.query_state
                )
                return DialogueTurn(
                    "explain_pending", render_partial_status(st, state_names_for(ctx.n)),
                    task=f"korean_permutation_induction_n{ctx.n}",
                    pending_partial=True,
                )
        if self._has_any(text, ("왜", "어떻게 알았", "근거")):
            if self.last is None:
                return DialogueTurn("no_context", "아직 기억하는 추론 답이 없습니다. 먼저 예시와 질문을 보내주세요.")
            return DialogueTurn(
                "explain", f"생각: {self.last.thought}\n답: {self.last.answer}",
                task=self.last_task, answer=self.last.answer,
                thought=self.last.thought, ok=True,
            )
        if self._has_any(text, ("답만", "답만 말해")):
            if self.last is None:
                return DialogueTurn("no_context", "아직 기억하는 답이 없습니다.")
            return DialogueTurn(
                "repeat_answer", self.last.answer, task=self.last_task,
                answer=self.last.answer, thought=self.last.thought, ok=True,
            )
        if self._has_any(text, ("다시 풀어", "다시 보여", "반복")):
            if self.last is None:
                return DialogueTurn("no_context", "아직 기억하는 추론 답이 없습니다.")
            return DialogueTurn(
                "repeat_solution", self.last.completion, task=self.last_task,
                answer=self.last.answer, thought=self.last.thought, ok=True,
            )
        if looks_like_korean_permutation_prompt(text):
            return self._answer_prompt(text)
        return DialogueTurn(
            "unsupported",
            "아직 이 대화 관리자는 예시 기반 순열 규칙 추론만 합니다. '도와줘'로 형식을 확인해 주세요.",
        )

    def handle(self, message: str) -> DialogueTurn:
        text = (message or "").strip()
        self.history.append({"role": "user", "text": message})
        turn = self._handle(text)
        self.history.append({"role": "assistant", "text": turn.reply})
        return turn


__all__ = ["KoreanInductionDialogue", "DEFAULT_N5", "DEFAULT_N6", "ROOT"]
