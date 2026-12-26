"""Limited multi-turn Korean dialogue shell over the five HANGUL-CORE tasks.

This is a deterministic dialogue-state prototype, not a learned chatbot.
It keeps a small explicit memory across turns (last problem, answer, thought,
pending quiz) and routes Korean follow-up utterances such as "왜?", "답만",
"문제 내줘", and "초기화".  Task solving always goes through the modular
parser -> reasoning core -> realizer -> verifier pipeline.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .induction_task import (
    apply_inferred,
    discriminating_demo_states,
    parse_induction_prompt,
    render_rule_decision,
    rule_evidence,
    transition_loglikelihoods,
)
from .task_registry import system_from_checkpoint


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CHECKPOINTS: dict[str, str] = {
    "color_rewrite": "results/hangul_core/e1b_matched/gru_seed0.pt",
    "box_move": "results/hangul_core/e2b_box_matched/gru_seed0.pt",
    "color_branch": "results/hangul_core/e7_branch/gru_seed0.pt",
    "number_mod10": "results/hangul_core/e9_number/gru_seed0.pt",
    "bracket_depth": "results/hangul_core/e12_bracket/gru_seed0.pt",
}

TASK_LABELS: dict[str, str] = {
    "color_rewrite": "색 규칙",
    "box_move": "상자 이동",
    "color_branch": "문 조건",
    "number_mod10": "수 연산",
    "bracket_depth": "괄호 깊이",
}

TASK_ALIASES: dict[str, tuple[str, ...]] = {
    "color_rewrite": ("색 규칙", "색 문제", "color_rewrite"),
    "box_move": ("상자 이동", "상자", "box_move"),
    "color_branch": ("문 조건", "color_branch"),
    "number_mod10": ("수 연산", "숫자 문제", "number_mod10"),
    "bracket_depth": ("괄호 깊이", "괄호", "bracket_depth"),
}


@dataclass(frozen=True)
class DialogueTurn:
    intent: str
    reply: str
    task: Optional[str] = None
    answer: Optional[str] = None
    thought: Optional[str] = None
    ok: Optional[bool] = None
    pending_quiz: bool = False
    pending_induction: bool = False
    pending_partial: bool = False


@dataclass(frozen=True)
class PendingQuiz:
    task: str
    prompt: str
    expected_answer: str
    thought: str
    answer_ok: bool


@dataclass(frozen=True)
class PendingInduction:
    task: str
    demo_before: tuple[int, ...]
    demo_after: tuple[int, ...]
    query_start: int
    repeats: int


class LimitedDialogueManager:
    """Stateful task-dialogue controller with deterministic Korean intent rules."""

    def __init__(
        self,
        systems: dict[str, Any],
        *,
        rng: random.Random | None = None,
        intent_classifier=None,
        intent_threshold: float = 0.55,
    ):
        self.systems = dict(systems)
        self.rng = rng or random.Random(0)
        self.intent_classifier = intent_classifier
        self.intent_threshold = float(intent_threshold)
        self.active_task: Optional[str] = None
        self.last_task: Optional[str] = None
        self.last_prompt: Optional[str] = None
        self.last_answer: Optional[str] = None
        self.last_thought: Optional[str] = None
        self.last_ok: Optional[bool] = None
        self.pending_quiz: Optional[PendingQuiz] = None
        self.pending_induction: Optional[PendingInduction] = None
        self._induction_logp: dict[str, Any] = {}
        self.history: list[dict[str, Any]] = []
        self._quiz_examples: Optional[dict[str, list[Any]]] = None

    @classmethod
    def from_default_checkpoints(
        cls,
        *,
        root: str | Path = ROOT,
        rng: random.Random | None = None,
        intent_classifier=None,
        intent_threshold: float = 0.55,
    ) -> "LimitedDialogueManager":
        root = Path(root)
        systems = {}
        for task, rel in DEFAULT_CHECKPOINTS.items():
            _task, system = system_from_checkpoint(root / rel, device="cpu")
            assert _task == task, (_task, task)
            systems[task] = system
        return cls(
            systems, rng=rng, intent_classifier=intent_classifier,
            intent_threshold=intent_threshold,
        )

    # ---------------------------------------------------------------- intents
    @staticmethod
    def _has_any(text: str, words: tuple[str, ...]) -> bool:
        lowered = text.lower()
        return any(w.lower() in lowered for w in words)

    def _is_reset(self, text: str) -> bool:
        return self._has_any(text, ("초기화", "리셋", "새로 시작", "대화 지워"))

    def _is_new_quiz(self, text: str) -> bool:
        return self._has_any(text, ("문제 내", "문제 줘", "문제 하나", "퀴즈", "새 문제", "출제"))

    def _is_help(self, text: str) -> bool:
        return self._has_any(text, ("도와", "사용법", "기능", "뭐 할 수", "무엇을 할 수", "도움말"))

    def _is_list_tasks(self, text: str) -> bool:
        return self._has_any(text, ("과제 목록", "과제 뭐", "어떤 과제", "무슨 과제", "과제가 뭐"))

    def _is_explain(self, text: str) -> bool:
        return self._has_any(text, ("왜", "어떻게", "설명", "자세히", "과정", "풀이 과정", "근거"))

    def _is_repeat_answer(self, text: str) -> bool:
        return self._has_any(text, ("답만", "답 뭐", "정답 뭐", "방금 답", "마지막 답", "답이 뭐", "답 알려"))

    def _is_repeat_problem(self, text: str) -> bool:
        return self._has_any(text, ("다시 풀", "다시 해", "한 번 더", "재풀이", "다시 계산"))

    def _is_greeting(self, text: str) -> bool:
        return self._has_any(text, ("안녕", "반가워", "반갑습니다", "hello", "하이"))

    def _is_correction(self, text: str) -> bool:
        return self._has_any(text, ("틀렸", "틀린", "아니야", "정정", "고쳐"))

    def _find_task_by_name(self, text: str) -> Optional[str]:
        for task, aliases in TASK_ALIASES.items():
            if self._has_any(text, aliases):
                return task
        return None

    def _classify_intent(self, text: str) -> Optional[str]:
        if self.intent_classifier is None:
            return None
        label, confidence = self.intent_classifier.predict(text)
        return label if float(confidence) >= self.intent_threshold else None

    def _task_scores(self, prompt: str) -> list[tuple[str, tuple[int, int]]]:
        """Rank parsers by how specific their matched state/operation surfaces are.

        A color parser sees "파랑" inside branch state "파랑,닫힘" and a branch
        alias may contain a color alias.  Prefer the parser with the longer
        matched state name and operation phrase before declaring ambiguity.
        """
        found: list[tuple[str, tuple[int, int]]] = []
        for task, system in self.systems.items():
            knowledge = system.knowledge
            try:
                if task == "box_move":
                    parsed = knowledge.parse_box_prompt(prompt)
                else:
                    parsed = knowledge.parse_color_prompt(prompt)
            except Exception:
                continue
            if hasattr(knowledge, "state_name"):
                state_name = str(knowledge.state_name(parsed.start_state_id))
            else:
                state_name = str(knowledge.states[parsed.start_state_id].name)
            matches = getattr(parsed, "raw_operation_matches", ())
            score = (len(state_name), sum(len(m) for m in matches))
            found.append((task, score))
        return found

    def _extract_problem(self, text: str) -> tuple[Optional[str], Optional[str], Optional[str]]:
        """Return (task, prompt, error_intent)."""
        candidates = [text]
        m = re.match(
            r"^(?:이\s+)?(?:문제|문제를 풀어줘|풀어줘|풀어|다음을 풀어줘)\s*[:：]?\s*",
            text,
        )
        if m and m.end() < len(text):
            candidates.append(text[m.end() :].strip())
        if "규칙:" in text or "규칙 :" in text or "시작" in text:
            # The full text and the prefix-stripped version are both tried.
            pass
        for candidate in candidates:
            if not candidate.strip():
                continue
            ranked = sorted(self._task_scores(candidate), key=lambda item: item[1], reverse=True)
            if len(ranked) == 1:
                return ranked[0][0], candidate, None
            if len(ranked) > 1:
                if ranked[0][1] > ranked[1][1]:
                    return ranked[0][0], candidate, None
                return None, None, "ambiguous_problem"
        if "규칙:" in text or "규칙 :" in text or "\n" in text:
            return None, None, "unrecognized_problem"
        return None, None, None

    # --------------------------------------------------------------- utilities
    def _save_solution(self, task: str, prompt: str, answer) -> None:
        self.active_task = task
        self.last_task = task
        self.last_prompt = prompt
        self.last_answer = str(answer.answer)
        self.last_thought = str(answer.thought)
        self.last_ok = bool(answer.ok)

    def _abstain_solution(self, task: str, prompt: str, answer) -> DialogueTurn:
        """Verification failed: do not present an answer as a confirmed result."""
        self.active_task = task
        self.last_task = task
        self.last_prompt = prompt
        self.last_answer = None
        self.last_thought = str(answer.thought)
        self.last_ok = False
        issues = getattr(getattr(answer, "verification", None), "issues", ())
        text = (
            "검증을 통과하지 못해서 답을 확정할 수 없습니다. 지금은 모르겠습니다.\n"
            f"검토한 생각 시도: {answer.thought}\n검증: 실패."
        )
        if issues:
            text += "\n검증 문제: " + " | ".join(map(str, issues))
        text += "\n문제를 다시 확인해 주시거나 다른 조건을 알려주세요. 확정된 답을 내지 않겠습니다."
        return DialogueTurn(
            "verification_failed", text, task=task, answer=None,
            thought=str(answer.thought), ok=False,
        )

    def _solution_text(self, task: str, answer, *, short: bool = False) -> str:
        label = TASK_LABELS[task]
        if short:
            return f"답은 '{answer.answer}'입니다."
        status = "통과했습니다" if answer.ok else "통과하지 못했습니다"
        text = f"[{label}] 생각: {answer.thought}\n답: {answer.answer}\n검증: {status}."
        if not answer.ok:
            issues = getattr(getattr(answer, "verification", None), "issues", ())
            if issues:
                text += "\n검증 문제: " + " | ".join(map(str, issues))
        return text

    def _help_text(self) -> str:
        task_lines = "\n".join(
            f"- {TASK_LABELS[t]}: `{t}`" for t in ("color_rewrite", "box_move", "color_branch", "number_mod10", "bracket_depth")
        )
        return (
            "할 수 있는 것:\n"
            "- 문제 문장을 그대로 보내면 다섯 과제 중 하나로 읽고 풉니다.\n"
            "- '왜?', '자세히 설명해줘' → 마지막 생각 궤적을 설명\n"
            "- '답만 말해줘' → 답만 다시 말함\n"
            "- '다시 풀어줘' → 마지막 문제 재실행\n"
            "- '색 규칙 문제 내줘' 같은 말로 과제별 퀴즈 한 문제\n"
            "- '숨은 규칙을 예시로 알려줄게.' + 예시·질문 → 예시로 규칙 추론(부족하면 추가 예시 요청)\n"
            "- '초기화' → 대화 메모리 삭제\n"
            f"과제: {task_lines}\n"
            "아직 일상 대화·상식 질문은 못 합니다."
        )

    # ------------------------------------------------------------- quiz logic
    def _load_quiz_examples(self) -> None:
        if self._quiz_examples is not None:
            return
        from .box_data import load_box_benchmark
        from .branch_data import load_branch_benchmark
        from .bracket_data import load_bracket_benchmark
        from .data import load_color_benchmark
        from .number_data import load_number_benchmark

        self._quiz_examples = {
            "color_rewrite": load_color_benchmark(style="compact", train_per_length=48, eval_per_answer=16).id_eval,
            "box_move": load_box_benchmark(style="compact", train_per_length=48, eval_per_answer=16).id_eval,
            "color_branch": load_branch_benchmark(style="compact").id_eval,
            "number_mod10": load_number_benchmark(style="compact").id_eval,
            "bracket_depth": load_bracket_benchmark(style="compact").id_eval,
        }

    def _make_quiz(self, task: str) -> DialogueTurn:
        self._load_quiz_examples()
        assert self._quiz_examples is not None
        examples = self._quiz_examples[task]
        example = None
        answer = None
        for candidate in self.rng.sample(examples, min(30, len(examples))):
            candidate_answer = self.systems[task].answer(candidate.prompt)
            if candidate_answer.ok:
                example = candidate
                answer = candidate_answer
                break
        if example is None or answer is None:
            return DialogueTurn(
                "quiz_unavailable",
                "검증을 통과한 퀴즈 예시를 찾지 못했습니다. 지금은 모르겠습니다. "
                "퀴즈 대신 문제를 직접 보내주세요.",
                task=task,
            )
        expected = str(example.answer)
        self.pending_quiz = PendingQuiz(
            task=task, prompt=example.prompt, expected_answer=expected,
            thought=str(answer.thought), answer_ok=bool(answer.ok),
        )
        # Keep last context point at the quiz problem so "왜?" works after
        # the user has answered/revealed; it is not exposed until then.
        self.active_task = task
        self.last_task = task
        self.last_prompt = example.prompt
        self.last_answer = expected
        self.last_thought = str(answer.thought)
        self.last_ok = bool(answer.ok)
        self.history.append({"role": "user", "text": f"[quiz requested: {task}]"})
        reply = (
            f"[{TASK_LABELS[task]} 퀴즈]\n{example.prompt}\n"
            "이 문제의 답이 뭐예요? 모르겠으면 '모르겠어'라고 말해 주세요."
        )
        return DialogueTurn("quiz", reply, task=task, answer=None, thought=None, pending_quiz=True)

    def _normalize_quiz_candidate(self, text: str) -> str:
        cleaned = text.strip().strip(" .!?~")
        prefixes = ("정답은", "정답", "답은", "답", "제 생각에는", "아마")
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if cleaned.startswith(prefix) and cleaned != prefix:
                    cleaned = cleaned[len(prefix) :].strip(" :：")
                    changed = True
                    break
        for suffix in ("입니다", "이에요", "예요", "이야", "야", "인 것 같아", "같아"):
            if cleaned.endswith(suffix) and len(cleaned) > len(suffix):
                cleaned = cleaned[: -len(suffix)].strip()
                break
        return cleaned.strip(" .!?~'\"")

    def _finish_pending(self) -> None:
        self.pending_quiz = None

    def _handle_pending(self, text: str) -> DialogueTurn:
        assert self.pending_quiz is not None
        q = self.pending_quiz
        if self._has_any(text, ("모르겠", "모르", "포기", "답 알려", "힌트", "정답 알려")):
            self._finish_pending()
            if not q.answer_ok:
                self.last_answer = None
                self.last_ok = False
                reply = "이 퀴즈의 답을 검증하지 못했습니다. 지금은 모르겠습니다. 확정할 수 없습니다."
                self.history.append({"role": "assistant", "text": reply})
                return DialogueTurn(
                    "verification_failed", reply, task=q.task,
                    answer=None, thought=q.thought, ok=False,
                )
            reply = f"정답은 '{q.expected_answer}'입니다.\n생각: {q.thought}\n검증: {'통과' if q.answer_ok else '실패'}."
            self.history.append({"role": "assistant", "text": reply})
            return DialogueTurn("reveal_quiz", reply, task=q.task, answer=q.expected_answer, thought=q.thought, ok=q.answer_ok)
        candidate = self._normalize_quiz_candidate(text)
        if candidate == q.expected_answer or q.expected_answer in candidate:
            self._finish_pending()
            reply = f"맞아요! 정답은 '{q.expected_answer}'입니다.\n생각: {q.thought}"
            self.history.append({"role": "assistant", "text": reply})
            return DialogueTurn("quiz_correct", reply, task=q.task, answer=q.expected_answer, thought=q.thought, ok=q.answer_ok)
        if self._is_correction(text) or self._is_help(text):
            # A correction statement is not a quiz answer; treat it as chat.
            pass
        reply = (
            f"아니에요. 제 계산으로는 '{q.expected_answer}'입니다. 다시 말해 보거나 "
            "'모르겠어'라고 말해 주세요."
        )
        return DialogueTurn("quiz_wrong", reply, task=q.task, answer=q.expected_answer, thought=q.thought, ok=q.answer_ok, pending_quiz=True)

    # -------------------------------------------------- induction / evidence gate
    def _induction_logp_for(self, task: str):
        if task not in self._induction_logp:
            system = self.systems[task]
            knowledge = system.knowledge
            self._induction_logp[task] = transition_loglikelihoods(
                system, knowledge.n_states, knowledge.n_operations
            )
        return self._induction_logp[task]

    def _parse_induction_initial(self, text: str):
        if "숨은 규칙" not in text and "질문:" not in text:
            return None
        for task in ("color_rewrite", "number_mod10"):
            knowledge = self.systems[task].knowledge
            try:
                parsed = parse_induction_prompt(text, knowledge)
            except (KeyError, ValueError):
                continue
            return task, parsed
        return None

    def _parse_followup_demo(self, text: str, task: str):
        knowledge = self.systems[task].knowledge
        body = text.strip()
        body = re.sub(r"^(?:예시\s*\d*\s*[:：])\s*", "", body)
        if "→" not in body:
            return None
        left, right = body.split("→", 1)
        left = left.strip(" .?!\n\t")
        right = right.strip(" .?!\n\t")
        try:
            return knowledge.state_id(left), knowledge.state_id(right)
        except (KeyError, ValueError):
            return None

    def _induction_turn(
        self, task: str, before, after, query_start: int, repeats: int,
        *, prior: PendingInduction | None = None,
    ) -> DialogueTurn:
        knowledge = self.systems[task].knowledge
        logp = self._induction_logp_for(task)
        decision = rule_evidence(before, after, logp)
        if prior is None and decision["status"] != "decided":
            # Do not let a previous task answer masquerade as the current
            # induction context while asking for more evidence.
            self.last_task = self.last_prompt = None
            self.last_answer = self.last_thought = None
            self.last_ok = None
        if decision["status"] == "decided":
            op = decision["candidates"][0]
            after_ids = apply_inferred(self.systems[task], query_start, op, repeats)
            names = [knowledge.state_name(query_start)] + [
                knowledge.state_name(x) for x in after_ids
            ]
            thought = "→".join(names)
            answer = names[-1]
            self.pending_induction = None
            self.active_task = task
            self.last_task = task
            self.last_prompt = None
            self.last_answer = answer
            self.last_thought = thought
            self.last_ok = True
            reply = render_rule_decision(knowledge, decision, answer=answer)
            return DialogueTurn(
                "induction_decided", reply, task=task, answer=answer,
                thought=thought, ok=True,
            )
        if decision["status"] == "ambiguous":
            self.pending_induction = PendingInduction(
                task, tuple(before), tuple(after), query_start, repeats
            )
            reply = render_rule_decision(knowledge, decision)
            discriminating = discriminating_demo_states(logp, decision["candidates"])
            if discriminating:
                reply += (
                    f" 예를 들어 '{knowledge.state_name(discriminating[0])} 다음에는 "
                    "무엇이 되는지' 알려주세요."
                )
            return DialogueTurn(
                "induction_ambiguous", reply, task=task, pending_induction=True,
            )
        # inconsistent: reject the new evidence and keep the previous pending
        # induction context intact so the user can correct it.
        self.pending_induction = prior
        reply = render_rule_decision(knowledge, decision)
        if prior is not None:
            reply = (
                "추가하신 예시는 지금까지의 후보 규칙과 맞지 않습니다. "
                + reply
                + " 이전 예시들은 그대로 기억하고 있습니다."
            )
        return DialogueTurn(
            "induction_inconsistent", reply, task=task,
            pending_induction=prior is not None,
        )

    # ------------------------------------------------------------------- main
    def handle(self, message: str) -> DialogueTurn:
        text = (message or "").strip()
        self.history.append({"role": "user", "text": message})
        turn = self._handle(text)
        self.history.append({"role": "assistant", "text": turn.reply})
        return turn

    def _handle(self, text: str) -> DialogueTurn:
        if not text:
            return DialogueTurn("empty", "한국어로 메시지를 보내주세요.")

        if self.pending_induction is not None and not self._is_reset(text):
            demo = self._parse_followup_demo(text, self.pending_induction.task)
            if demo is not None:
                pending = self.pending_induction
                return self._induction_turn(
                    pending.task,
                    pending.demo_before + (demo[0],),
                    pending.demo_after + (demo[1],),
                    pending.query_start,
                    pending.repeats,
                    prior=pending,
                )
        initial = self._parse_induction_initial(text)
        if initial is not None:
            task, parsed = initial
            return self._induction_turn(
                task, parsed.demo_before, parsed.demo_after,
                parsed.query_start, parsed.repeats,
            )

        # Reveal words must be interpreted in the pending-quiz context before
        # any learned control intent can steal them (e.g. 모르겠어 -> help).
        if self.pending_quiz is not None and self._has_any(
            text, ("모르겠", "모르", "포기", "답 알려", "힌트", "정답 알려")
        ):
            return self._handle_pending(text)

        # Do not ask the short-utterance intent model about a full task prompt.
        looks_like_problem = "\n" in text or "규칙:" in text or "규칙 :" in text
        learned = None if looks_like_problem else self._classify_intent(text)
        if learned is None:
            is_reset = self._is_reset(text)
            is_greeting = self._is_greeting(text)
            is_help = self._is_help(text)
            is_list_tasks = self._is_list_tasks(text)
            is_new_quiz = self._is_new_quiz(text)
            is_explain = self._is_explain(text)
            is_repeat_answer = self._is_repeat_answer(text)
            is_repeat_problem = self._is_repeat_problem(text)
            is_correction = self._is_correction(text)
        else:
            # High-confidence learned intent takes precedence; if it is
            # unsupported, all flags stay false and normal prompt parsing runs.
            is_reset = learned == "reset"
            is_greeting = learned == "greeting"
            is_help = learned == "help"
            is_list_tasks = learned == "list_tasks"
            is_new_quiz = learned == "new_quiz"
            is_explain = learned == "explain"
            is_repeat_answer = learned == "repeat_answer"
            is_repeat_problem = learned == "repeat_problem"
            is_correction = learned == "correction"

        control = (
            is_reset or is_new_quiz or is_help or is_greeting or is_list_tasks
        )
        if self.pending_quiz is not None and not control and not is_repeat_problem:
            # A full new problem also escapes the answer-taking mode.
            if "규칙:" not in text and "규칙 :" not in text:
                return self._handle_pending(text)

        if is_reset:
            self.active_task = None
            self.last_task = self.last_prompt = self.last_answer = self.last_thought = None
            self.last_ok = None
            self.pending_quiz = None
            self.pending_induction = None
            return DialogueTurn("reset", "대화 메모리를 초기화했습니다. 새 문제를 보내주세요.")
        if is_greeting:
            return DialogueTurn(
                "greeting",
                "안녕하세요. 저는 다섯 가지 한국어 상태추론 과제를 푸는 작은 모듈형 실험 모델입니다. "
                "문제를 보내거나 '도와줘'라고 말해 주세요.",
            )
        if is_help:
            return DialogueTurn("help", self._help_text())
        if is_list_tasks:
            return DialogueTurn(
                "list_tasks",
                "\n".join(f"- {TASK_LABELS[t]} (`{t}`)" for t in self.systems),
            )
        if is_new_quiz:
            task = self._find_task_by_name(text) or self.active_task
            if task is None:
                return DialogueTurn(
                    "quiz_need_task",
                    "어떤 과제로 낼까요? 색 규칙, 상자 이동, 문 조건, 수 연산, 괄호 깊이 중에서 골라서 말해 주세요.",
                )
            return self._make_quiz(task)
        if is_explain:
            if self.last_task is None or self.last_thought is None:
                return DialogueTurn("no_context", "아직 풀어드린 문제가 없어요. 먼저 문제를 보내주세요.")
            status = "통과했습니다" if self.last_ok else "통과하지 못했습니다"
            reply = (
                f"마지막 문제는 [{TASK_LABELS[self.last_task]}]였습니다.\n"
                f"제가 따라간 상태 변화: {self.last_thought}\n"
                f"이 궤적은 지식 팩의 규칙과 대조해 검증기를 {status}."
            )
            return DialogueTurn("explain", reply, task=self.last_task, answer=self.last_answer, thought=self.last_thought, ok=self.last_ok)
        if is_repeat_answer:
            if self.last_answer is None:
                return DialogueTurn("no_context", "아직 기억하는 답이 없어요. 먼저 문제를 보내주세요.")
            return DialogueTurn("repeat_answer", f"답은 '{self.last_answer}'입니다.", task=self.last_task, answer=self.last_answer, thought=self.last_thought, ok=self.last_ok)
        if is_repeat_problem:
            if self.last_prompt is None or self.last_task is None:
                return DialogueTurn("no_context", "다시 풀 문제가 없어요. 먼저 문제를 보내주세요.")
            try:
                answer = self.systems[self.last_task].answer(self.last_prompt)
            except Exception as exc:
                return DialogueTurn("error", f"다시 푸는 중 문제가 생겼어요: {exc}", task=self.last_task)
            self.pending_quiz = None
            if not answer.ok:
                return self._abstain_solution(self.last_task, self.last_prompt, answer)
            self._save_solution(self.last_task, self.last_prompt, answer)
            return DialogueTurn("resolve", self._solution_text(self.last_task, answer), task=self.last_task, answer=str(answer.answer), thought=str(answer.thought), ok=bool(answer.ok))
        if is_correction and self.last_answer is not None and self.pending_quiz is None:
            status = "제 검증 결과는 통과였습니다" if self.last_ok else "제 검증 결과는 실패였습니다"
            return DialogueTurn(
                "correction_query",
                f"제 답은 '{self.last_answer}'였고 {status}. 어느 부분이 다른지 말씀해 주시거나 문제를 다시 보내주시면 다시 풀어볼게요.",
                task=self.last_task, answer=self.last_answer, thought=self.last_thought, ok=self.last_ok,
            )

        task, prompt, error_intent = self._extract_problem(text)
        if task is not None and prompt is not None:
            try:
                answer = self.systems[task].answer(prompt)
            except Exception as exc:
                return DialogueTurn("error", f"문제를 풀지 못했어요: {exc}", task=task)
            self.pending_quiz = None
            if not answer.ok:
                return self._abstain_solution(task, prompt, answer)
            self._save_solution(task, prompt, answer)
            return DialogueTurn(
                "solve", self._solution_text(task, answer), task=task,
                answer=str(answer.answer), thought=str(answer.thought), ok=bool(answer.ok),
            )
        if error_intent == "ambiguous_problem":
            return DialogueTurn("ambiguous_problem", "과제를 하나로 정하지 못했어요. 과제 이름을 먼저 말해 주세요 (색 규칙, 상자 이동, 문 조건, 수 연산, 괄호 깊이).")
        if error_intent == "unrecognized_problem":
            return DialogueTurn("unrecognized_problem", "문제 문장을 이해하지 못했어요. 지금은 지식 팩에 있는 다섯 과제의 문형만 읽을 수 있습니다.")

        return DialogueTurn(
            "unsupported",
            "아직 그런 대화는 할 수 없어요. 저는 색 규칙·상자 이동·문 조건·수 연산·괄호 깊이 과제만 풀 수 있습니다. "
            "'도와줘'라고 하면 사용법을 알려드릴게요.",
        )


__all__ = [
    "DialogueTurn", "PendingQuiz", "PendingInduction", "LimitedDialogueManager", "TASK_LABELS",
    "DEFAULT_CHECKPOINTS", "ROOT",
]
