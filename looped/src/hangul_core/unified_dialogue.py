"""E35: route Korean utterances between the task dialogue and permutation dialogue."""
from __future__ import annotations

import random
import time
from pathlib import Path

from .affine_dialogue import AffineInductionDialogue, looks_like_affine_prompt
from .dihedral_dialogue import DihedralConsensusDialogue, looks_like_d7_prompt
from .dialogue import DialogueTurn, LimitedDialogueManager, ROOT
from .korean_induction_dialogue import KoreanInductionDialogue
from .korean_permutation_paraphrase import looks_like_korean_permutation_prompt
from .program_dialogue import (
    ProgramInductionDialogue,
    looks_like_program_prompt,
    parse_program_rule_query,
)
from .self_questioning import BudgetedSelfQuestioningLoop, MethodOutcome
from .seven_state_paraphrase import (
    canonical_prompt_for, canonicalize_paraphrase, detect_rule_families,
    parse_paraphrase_prompt,
)
from .tools import ToolCall, ToolSelector, build_default_registry
from .tool_sequence_dialogue import ToolSequenceDialogue, looks_like_sequence_prompt
from .tool_sequence_composer import TOOL_NAMES, build_unary_tool_registry


class UnifiedDialogueManager:
    """Small deterministic router over LimitedDialogueManager and KoreanInductionDialogue."""

    def __init__(
        self, main: LimitedDialogueManager, korean: KoreanInductionDialogue,
        d7: DihedralConsensusDialogue | None = None, cross_verify_main: bool = True,
    ):
        self.main = main
        self.korean = korean
        self.affine = AffineInductionDialogue()
        self.d7 = d7
        self.active: str | None = None
        self.tools = build_default_registry(self.main.systems)
        self.tools.merge(build_unary_tool_registry())
        self.program = ProgramInductionDialogue(self.tools)
        self.toolseq = ToolSequenceDialogue(
            registry=self.tools, tool_names=TOOL_NAMES, max_depth=3,
        )
        self.korean.tools = self.tools
        self.affine.tools = self.tools
        if self.d7 is not None:
            self.d7.tools = self.tools
        self.last_tool_call: ToolCall | None = None
        self.last_tool_result = None
        self.last_self_question = None
        self.pending_clarification = None
        self.pending_recovery = None
        self.last_recovery = None
        self.tool_events: list[dict] = []
        self.trace: list[dict] = []
        self.trace_turns: list[dict] = []
        self.turn_count = 0
        self.history: list[dict[str, str]] = []
        self.cross_verify_main = bool(cross_verify_main)

    @classmethod
    def from_default_checkpoints(
        cls,
        *,
        root: str | Path = ROOT,
        rng: random.Random | None = None,
        intent_classifier=None,
        intent_threshold: float = 0.55,
    ) -> "UnifiedDialogueManager":
        root = Path(root)
        main = LimitedDialogueManager.from_default_checkpoints(
            root=root, rng=rng, intent_classifier=intent_classifier,
            intent_threshold=intent_threshold,
        )
        korean = KoreanInductionDialogue.from_checkpoints(
            n5_path=root / "results/hangul_core/e23_permutation_induction_n5/seed0.pt",
            n6_path=root / "results/hangul_core/e25_permutation_induction_n6/seed0.pt",
        )
        d7 = DihedralConsensusDialogue.from_wide_d7_checkpoints(
            threshold=2, fallback=True
        )
        return cls(main, korean, d7=d7)

    @staticmethod
    def _has_any(text: str, words) -> bool:
        return any(word in text for word in words)

    @staticmethod
    def _is_perm_prompt(text: str) -> bool:
        return looks_like_korean_permutation_prompt(text)

    def _is_followup(self, text: str) -> bool:
        return self._has_any(
            text, ("왜", "어떻게 알았", "근거", "답만", "다시 풀어", "다시 보여", "반복")
        )

    def _route(self, text: str) -> str:
        if looks_like_sequence_prompt(text):
            return "toolseq"
        if self.toolseq.pending is not None and ("→" in text or self._is_followup(text)):
            return "toolseq"
        if looks_like_program_prompt(text):
            return "program"
        if self.program.pending is not None and ("→" in text or self._is_followup(text)):
            return "program"
        if self.d7 is not None and looks_like_d7_prompt(text):
            return "d7"
        if self.d7 is not None and getattr(self.d7, "pending", None) is not None and (
            "→" in text or self._is_followup(text)
        ):
            return "d7"
        if looks_like_affine_prompt(text):
            return "affine"
        if self._is_perm_prompt(text):
            return "korean"
        if self.korean.pending_partial is not None and (
            "→" in text or self._is_followup(text)
        ):
            return "korean"
        if self.active == "korean" and self._is_followup(text):
            return "korean"
        if self.affine.pending is not None and ("→" in text or self._is_followup(text)):
            return "affine"
        if self.active == "affine" and self._is_followup(text):
            return "affine"
        if self.d7 is not None and self.active == "d7" and self._is_followup(text):
            return "d7"
        if self.active == "program" and (
            parse_program_rule_query(text) is not None or self._is_followup(text)
        ):
            return "program"
        if self.active == "toolseq" and self._is_followup(text):
            return "toolseq"
        return "main"

    def _reset_both(self) -> DialogueTurn:
        self.main.handle("초기화")
        self.korean.handle("초기화")
        self.affine.handle("초기화")
        self.program.handle("초기화")
        self.toolseq.handle("초기화")
        if self.d7 is not None:
            self.d7.handle("초기화")
        self.last_tool_call = None
        self.last_tool_result = None
        self.last_self_question = None
        self.pending_clarification = None
        self.pending_recovery = None
        self.last_recovery = None
        self.tool_events = []
        self.active = None
        return DialogueTurn("reset", "두 대화의 메모리를 모두 초기화했습니다. 새 문제를 보내주세요.")

    def _help_both(self) -> DialogueTurn:
        main_turn = self.main.handle("도와줘")
        return DialogueTurn(
            "help",
            main_turn.reply
            + "\n\n[한국어 순열 규칙 귀납 대화]\n"
            + self.korean._help()
            + "\n\n[한국어 일차함수 규칙 귀납 대화]\n"
            + self.affine._help()
            + ("\n\n[한국어 D7 이동·반사 규칙 귀납 대화]\n" + self.d7._help() if self.d7 is not None else "")
            + "\n\n[한국어 원자 프로그램 규칙 귀납 대화]\n" + self.program._help()
            + "\n\n[한국어 도구 조합 규칙 대화]\n" + self.toolseq._help()
            + "\n\n[외부 도구]\n" + self.tools.describe(),
        )

    def _tool_after_verification_failure(self, original_text: str, turn: DialogueTurn) -> DialogueTurn:
        """When the neural core cannot verify, emit a tool call and use the tool result."""
        task = turn.task
        call = ToolSelector.select(
            "main_verification_failed", task=task, prompt=original_text
        )
        self.last_tool_call = call
        result = self.tools.call(call)
        self.last_tool_result = result
        if result.ok and result.output is not None:
            outcome = MethodOutcome(
                "exact_task_solver", "decided", (result.output,), calls=1,
                detail="informative internal tool result",
            )
        else:
            outcome = MethodOutcome(
                "exact_task_solver", "inconsistent", (), calls=1,
                detail=result.error or "tool failed",
            )
        loop = BudgetedSelfQuestioningLoop(
            [("exact_task_solver", lambda _before, _after, _query: outcome)],
            max_steps=1,
        )
        self.last_self_question = loop.run((), (), 0)
        if self.last_self_question.status == "solved":
            self.pending_recovery = None
            self.last_recovery = None
            reply = (
                "검증을 통과하지 못해 단독 추론만으로는 답을 확정할 수 없습니다. 지금은 모르겠습니다.\n"
                "스스로 하위 질문을 만들어 외부 도구 `exact_task_solver`를 호출했습니다.\n"
                f"도구 결과: '{result.output}' (지식 팩의 전이표를 직접 적용한 계산)\n"
                "이 답은 신경 코어의 확신이 아니라 외부 도구의 계산 결과입니다."
            )
            turn_out = DialogueTurn(
                "tool_answer", reply, task=task, answer=str(result.output),
                thought=f"exact_task_solver({task}) → {result.output}", ok=True,
            )
        else:
            self.last_recovery = self._recovery_plan(task, original_text, result.error)
            self.pending_recovery = self.last_recovery
            reply = (
                "검증에 실패했고 외부 도구 `exact_task_solver` 호출도 성공하지 못했습니다. "
                f"지금은 모르겠습니다. 오류: {result.error}\n"
                f"대안 질문(probe): {self.last_recovery['probe']}\n"
                "복구 경로: " + " / ".join(self.last_recovery["paths"])
            )
            turn_out = DialogueTurn(
                "tool_failed", reply, task=task, answer=None, ok=False,
            )
        self.tool_events.append({
            "task": task, "call": call.to_dict(),
            "result_ok": result.ok, "output": result.output, "error": result.error,
            "next_intent": turn_out.intent,
        })
        return turn_out

    @staticmethod
    def _recovery_plan(task: str, original_text: str, error) -> dict:
        task_ko = {
            "bracket_depth": "괄호 깊이",
            "color_rewrite": "색 규칙",
            "box_move": "상자 이동",
            "color_branch": "조건 분기",
            "number_mod10": "수 규칙",
        }.get(task, str(task))
        probe = (
            f"원문의 시작 상태·연산 순서·질문이 정확한가요? ({task_ko} 문제) "
            "일부가 빠지거나 잘못 들어갔다면 원문을 고쳐 다시 보내 주세요."
        )
        if task == "bracket_depth":
            probe += " 시작 깊이와 여는/닫는 괄호 개수를 확인해 주세요."
        return {
            "task": task,
            "text": original_text,
            "probe": probe,
            "paths": [
                "같은 문제를 다시 보내거나 '다시 시도'라고 말하면 exact_task_solver를 재호출합니다.",
                "원문을 수정해 다시 보내 주세요(시작 상태·규칙 순서·질문).",
                "'초기화' 후 다른 문제로 넘어갈 수 있습니다.",
            ],
            "error": error,
        }

    def _retry_recovery(self) -> DialogueTurn:
        rec = self.pending_recovery
        if rec is None:
            return DialogueTurn("no_pending_recovery", "재시도할 실패 문제가 없습니다.")
        fake = DialogueTurn(
            "verification_failed", "복구 재시도", task=rec["task"], answer=None, ok=False,
        )
        return self._tool_after_verification_failure(rec["text"], fake)

    def _adopt_dialogue_tool_trace(self, dialogue) -> None:
        call = getattr(dialogue, "last_tool_call", None)
        if call is not None:
            self.last_tool_call = call
            self.last_tool_result = getattr(dialogue, "last_tool_result", None)
        # Append every event not yet adopted (not only the most recent one).
        # Within one turn a dialogue may analyze both the initial and follow-up
        # evidence, producing more than one candidate-search tool event.
        existing = {id(event) for event in self.tool_events}
        for event in getattr(dialogue, "tool_events", []):
            if id(event) not in existing:
                self.tool_events.append(event)
                existing.add(id(event))

    def _verify_main_answer(self, original_text: str, turn: DialogueTurn) -> DialogueTurn:
        """Cross-check a verified main answer with the exact task simulator."""
        task = turn.task
        call = ToolSelector.select(
            "main_answer_verification", task=task, prompt=original_text
        )
        self.last_tool_call = call
        result = self.tools.call(call)
        self.last_tool_result = result
        if not result.ok or result.output is None:
            self.tool_events.append({
                "task": task, "call": call.to_dict(),
                "result_ok": False, "output": result.output, "error": result.error,
                "next_intent": "solve_tool_error",
            })
            return turn
        if str(result.output) == str(turn.answer):
            self.tool_events.append({
                "task": task, "call": call.to_dict(),
                "result_ok": True, "output": result.output, "error": None,
                "next_intent": "solve_cross_verified",
            })
            return turn
        reply = (
            f"신경 코어의 답 '{turn.answer}'과 정확한 지식 전이표 계산 "
            f"'{result.output}'이 일치하지 않습니다. "
            f"도구 `exact_task_solver`의 계산 결과 '{result.output}'을 채택합니다."
        )
        self.tool_events.append({
            "task": task, "call": call.to_dict(),
            "result_ok": True, "output": result.output, "error": None,
            "next_intent": "verified_correction",
            "neural_answer": turn.answer,
        })
        self.main.last_answer = result.output
        self.main.last_thought = f"exact_task_solver({task}) → {result.output}"
        self.main.last_ok = True
        return DialogueTurn(
            "verified_correction", reply, task=task, answer=result.output,
            thought=self.main.last_thought, ok=True,
        )

    def _resolve_clarification(self, text: str) -> DialogueTurn:
        pending = self.pending_clarification
        if pending is None:
            return DialogueTurn("no_pending_clarification", "대기 중인 규칙 family 질문이 없습니다.")
        fams = [f for f in detect_rule_families(text) if f in pending["families"]]
        if len(fams) != 1:
            return DialogueTurn(
                "clarify_rule_family",
                "아직 규칙 family를 하나로 정할 수 없습니다. "
                "일차함수, 이동·반사, 원자 프로그램, 도구 조합 중 하나로 말해 주세요. "
                "지금은 답을 확정할 수 없습니다.",
                task=None, answer=None, ok=False,
            )
        family = fams[0]
        try:
            before, after, query = parse_paraphrase_prompt(pending["text"], family)
        except (ValueError, KeyError) as exc:
            return DialogueTurn(
                "clarification_parse_failed",
                f"선택하신 {family} 규칙으로는 원래 예시를 해석하지 못했습니다: {exc}. "
                "다시 확인해 주세요. 지금은 답을 확정할 수 없습니다.",
                task=None, answer=None, ok=False,
            )
        canonical = canonical_prompt_for(family, before, after, query)
        self.pending_clarification = None
        if family == "affine":
            turn = self.affine.handle(canonical)
            self.active = "affine"
            self._adopt_dialogue_tool_trace(self.affine)
        elif family == "d7":
            turn = self.d7.handle(canonical)
            self.active = "d7"
            self._adopt_dialogue_tool_trace(self.d7)
        elif family == "program":
            turn = self.program.handle(canonical)
            self.active = "program"
            self._adopt_dialogue_tool_trace(self.program)
        else:
            turn = self.toolseq.handle(canonical)
            self.active = "toolseq"
            self._adopt_dialogue_tool_trace(self.toolseq)
        return turn

    def _handle_impl(self, message: str) -> DialogueTurn:
        text = (message or "").strip()
        self.history.append({"role": "user", "text": message})
        self.last_tool_call = None
        self.last_tool_result = None
        self.last_self_question = None
        self.last_recovery = None
        if not text:
            turn = DialogueTurn("empty", "한국어 메시지를 보내주세요. '도와줘'로 형식을 볼 수 있습니다.")
            self.history.append({"role": "assistant", "text": turn.reply})
            return turn
        if self._has_any(text, ("도와줘", "도움", "형식 알려")):
            turn = self._help_both()
            self.active = "main"
        elif self._has_any(text, ("초기화", "리셋")):
            turn = self._reset_both()
        else:
            if self.pending_recovery is not None and self._has_any(
                text, ("다시 시도", "재시도", "retry")
            ):
                turn = self._retry_recovery()
                self.history.append({"role": "assistant", "text": turn.reply})
                return turn
            self.pending_recovery = None
            new_prompt_marker = any(
                marker in text for marker in ("예시", "예제", "힌트", "질문", "보기", "→", "->", "=>", "⇒")
            )
            if self.pending_clarification is not None and not new_prompt_marker:
                turn = self._resolve_clarification(text)
                self.history.append({"role": "assistant", "text": turn.reply})
                return turn
            if new_prompt_marker:
                self.pending_clarification = None
            info = canonicalize_paraphrase(text)
            if info is not None:
                route, dialogue_text = info
            else:
                fams = detect_rule_families(text)
                if len(fams) > 1 and any(
                    marker in text for marker in ("예시", "예제", "힌트", "질문", "보기", "→", "->", "=>", "⇒")
                ):
                    route = "clarify"
                    dialogue_text = text
                    self._clarify_families = fams
                else:
                    route = self._route(text)
                    dialogue_text = text
            if route == "clarify":
                ko = {"affine": "일차함수", "d7": "이동·반사", "program": "원자 프로그램", "toolseq": "도구 조합"}
                names = ", ".join(ko.get(f, f) for f in self._clarify_families)
                turn = DialogueTurn(
                    "clarify_rule_family",
                    f"규칙 family가 여러 개로 보입니다({names}). 어떤 규칙인지 하나로 정해 주세요. "
                    "지금은 답을 확정할 수 없습니다.",
                    task=None, answer=None, ok=False,
                )
                self.active = "clarify"
                self.pending_clarification = {
                    "text": text, "families": tuple(self._clarify_families),
                }
            elif route == "korean":
                turn = self.korean.handle(dialogue_text)
                self.active = "korean"
                self._adopt_dialogue_tool_trace(self.korean)
            elif route == "affine":
                turn = self.affine.handle(dialogue_text)
                self.active = "affine"
                self._adopt_dialogue_tool_trace(self.affine)
            elif route == "d7":
                turn = self.d7.handle(dialogue_text)
                self.active = "d7"
                self._adopt_dialogue_tool_trace(self.d7)
            elif route == "program":
                turn = self.program.handle(dialogue_text)
                self.active = "program"
                self._adopt_dialogue_tool_trace(self.program)
            elif route == "toolseq":
                turn = self.toolseq.handle(dialogue_text)
                self.active = "toolseq"
                self._adopt_dialogue_tool_trace(self.toolseq)
            else:
                turn = self.main.handle(dialogue_text)
                self.active = "main"
                if turn.intent == "verification_failed":
                    turn = self._tool_after_verification_failure(text, turn)
                elif turn.intent == "solve" and self.cross_verify_main:
                    turn = self._verify_main_answer(text, turn)
        self.history.append({"role": "assistant", "text": turn.reply})
        return turn

    @staticmethod
    def _trace_event_base(turn_no: int, kind: str, source: str, name=None,
                         status: str | None = None, latency_ms=None, details=None):
        return {
            "seq": None,
            "turn": turn_no,
            "kind": kind,
            "source": source,
            "name": name,
            "status": status,
            "latency_ms": latency_ms,
            "cost_units": 1.0 if source == "registry_call" else None,
            "details": details or {},
        }

    def _normalize_tool_event(self, event: dict, turn_no: int) -> dict:
        raw_kind = event.get("kind")
        next_intent = event.get("next_intent")
        call = event.get("call")
        name = call.get("name") if isinstance(call, dict) else None
        if raw_kind and "probe_proposal" in raw_kind or raw_kind == "program_query_proposal":
            kind, status = "probe_proposal", "proposed"
        elif raw_kind == "program_promotion":
            kind, status = "promotion", "promoted"
        elif next_intent in ("tool_failed", "solve_tool_error") or event.get("result_ok") is False:
            kind, status = "failure", "failed"
        elif call is not None:
            kind, status = "tool_call", "ok" if event.get("result_ok", True) else "failed"
        else:
            kind = "analysis"
            status = str(next_intent or raw_kind or "reported")
        rec = self._trace_event_base(turn_no, kind, "tool_event", name, status, None, event)
        rec["raw_kind"] = raw_kind
        return rec

    def _record_turn_trace(self, turn_no: int, turn: DialogueTurn, elapsed_ms: float,
                           prev_events: int, prev_calls: int) -> None:
        new_events = self.tool_events[prev_events:] if len(self.tool_events) >= prev_events else []
        new_calls = self.tools.call_history[prev_calls:] if len(self.tools.call_history) >= prev_calls else []
        for event in new_events:
            rec = self._normalize_tool_event(event, turn_no)
            rec["seq"] = len(self.trace)
            self.trace.append(rec)
        for call in new_calls:
            rec = self._trace_event_base(
                turn_no, "tool_call", "registry_call", call["name"],
                "ok" if call["ok"] else "failed", call["latency_ms"], call,
            )
            rec["seq"] = len(self.trace)
            self.trace.append(rec)
        self.trace_turns.append({
            "turn": turn_no,
            "intent": turn.intent,
            "task": turn.task,
            "active": self.active,
            "latency_ms": elapsed_ms,
            "tool_call_count": len(new_calls),
            "tool_call_latency_ms": sum(c["latency_ms"] for c in new_calls),
            "tool_event_count": len(new_events),
        })

    def trace_summary(self) -> dict:
        from collections import Counter
        kinds = Counter(r["kind"] for r in self.trace)
        sources = Counter(r["source"] for r in self.trace)
        lat = [r["latency_ms"] for r in self.trace
               if r["kind"] == "tool_call" and r["latency_ms"] is not None]
        return {
            "n_events": len(self.trace),
            "n_turns": len(self.trace_turns),
            "kinds": dict(kinds),
            "sources": dict(sources),
            "n_tool_call_latencies": len(lat),
            "total_tool_latency_ms": sum(lat),
            "mean_tool_latency_ms": sum(lat) / len(lat) if lat else None,
        }

    def handle(self, message: str) -> DialogueTurn:
        started = time.perf_counter()
        prev_events = len(self.tool_events)
        prev_calls = len(self.tools.call_history)
        self.turn_count += 1
        turn = self._handle_impl(message)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._record_turn_trace(self.turn_count, turn, elapsed_ms, prev_events, prev_calls)
        return turn


__all__ = ["UnifiedDialogueManager"]
