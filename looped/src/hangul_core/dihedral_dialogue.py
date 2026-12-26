"""E48: Korean D7 shift/reflection dialogue with a three-seed agreement gate."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import torch

from .dialogue import DialogueTurn
from .dihedral_induction import dihedral_functions
from .korean_permutation_induction import encode_episode
from .permutation_induction import InContextPermutationCore
from .tools import ToolSelector


D7_NAMES = ("해", "달", "별", "구름", "비", "눈", "바람")
D7_TASK = "korean_dihedral_induction"


@dataclass(frozen=True)
class PendingDihedralEvidence:
    demo_before: tuple[int, ...]
    demo_after: tuple[int, ...]
    query_state: int


def make_d7_prompt(demo_before, demo_after, query_state: int) -> str:
    pairs = ", ".join(
        f"{D7_NAMES[int(b)]}→{D7_NAMES[int(a)]}"
        for b, a in zip(demo_before, demo_after)
    )
    return (
        "이동·반사 규칙을 예시로 알려줄게.\n"
        "상태 수: 7\n"
        f"예시: {pairs}\n"
        f"질문: {D7_NAMES[int(query_state)]} 다음은?\n"
    )


def parse_d7_prompt(text: str):
    if "이동·반사 규칙" not in text or "일차 규칙" in text:
        raise ValueError("not a Korean D7 prompt")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    demo_line = next((ln for ln in lines if ln.startswith("예시")), None)
    query_line = next((ln for ln in lines if ln.startswith("질문")), None)
    if demo_line is None or query_line is None or ":" not in demo_line or ":" not in query_line:
        raise ValueError("missing 예시/질문 line")
    name_to_id = {name: i for i, name in enumerate(D7_NAMES)}
    before, after = [], []
    for part in demo_line.split(":", 1)[1].split(","):
        leaves = [p.strip() for p in re.split(r"→|->|=>", part)]
        if len(leaves) != 2:
            raise ValueError("bad D7 demo pair")
        before.append(name_to_id[leaves[0]])
        after.append(name_to_id[leaves[1]])
    q_token = query_line.split(":", 1)[1].strip().split()[0].strip(" ?.!")
    query = name_to_id[q_token]
    return tuple(before), tuple(after), query


def looks_like_d7_prompt(text: str) -> bool:
    if "이동·반사 규칙" not in text or "일차 규칙" in text:
        return False
    try:
        parse_d7_prompt(text)
    except (ValueError, KeyError):
        return False
    return True


class DihedralConsensusDialogue:
    def __init__(self, models, threshold: int = 2, fallback: bool = False, tools=None):
        self.models = [m.eval() for m in models]
        self.threshold = int(threshold)
        self.fallback = bool(fallback)
        self.tools = tools
        self.last_answer: str | None = None
        self.last_thought: str | None = None
        self.pending: PendingDihedralEvidence | None = None
        self.last_tool_call = None
        self.last_tool_result = None
        self.tool_events: list[dict] = []

    @classmethod
    def from_wide_d7_checkpoints(
        cls, threshold: int = 2, fallback: bool = False, tools=None
    ) -> "DihedralConsensusDialogue":
        models = []
        for seed in range(3):
            model, _cfg = InContextPermutationCore.load(
                Path("results/hangul_core/e42_wide_d7") / f"seed{seed}.pt"
            )
            models.append(model)
        return cls(models, threshold=threshold, fallback=fallback, tools=tools)

    def _help(self) -> str:
        return (
            "이동·반사(D7) 규칙을 예시로 추론합니다. 한국어 상태 이름은 "
            + "·".join(D7_NAMES) + " (7개).\n"
            "이동·반사 규칙을 예시로 알려줄게.\n상태 수: 7\n"
            "예시: 해→달, 달→별\n질문: 별 다음은?\n"
            "3개 wide 모델이 2개 이상 동의할 때만 답하고, 아니면 모르겠다고 보류합니다. "
            "예시가 1개면 후보 답을 보여주고 probe 질문을 이어서 처리합니다."
        )

    @staticmethod
    def _candidates(before, after):
        if len(set(before)) != len(before):
            return []
        return [
            f for f in dihedral_functions(7)
            if all((f[0] * b + f[1]) % 7 == a for b, a in zip(before, after))
        ]

    def _candidate_info(self, before, after, query: int):
        if self.tools is not None:
            if len(set(before)) != len(before):
                return {
                    "status": "inconsistent", "n_candidates": 0,
                    "answer_candidates": [], "probe_state": None,
                    "candidate_functions": [],
                }
            call = ToolSelector.select(
                "dihedral_partial",
                demo_before=list(before), demo_after=list(after), query=query,
            )
            result = self.tools.call(call)
            self.last_tool_call = call
            self.last_tool_result = result
            self.tool_events.append({
                "kind": "dihedral_partial", "call": call.to_dict(),
                "result_ok": result.ok, "output": result.output,
                "details": result.details if result.ok else {"error": result.error},
            })
            if not result.ok:
                return {
                    "status": "inconsistent", "n_candidates": 0,
                    "answer_candidates": [], "probe_state": None,
                    "candidate_functions": [],
                }
            return result.details
        cands = self._candidates(before, after)
        if not cands:
            return {
                "status": "inconsistent", "n_candidates": 0,
                "answer_candidates": [], "probe_state": None,
                "candidate_functions": [],
            }
        answers = sorted({(f[0] * query + f[1]) % 7 for f in cands})
        probe = (
            next((s for s in range(7) if s not in before and s != query), None)
            if len(answers) > 1 else None
        )
        return {
            "status": "decided" if len(answers) == 1 else "ambiguous",
            "n_candidates": len(cands), "answer_candidates": answers,
            "probe_state": probe, "candidate_functions": [list(f) for f in cands],
        }

    def _partial_turn(self, before, after, query: int) -> DialogueTurn:
        info = self._candidate_info(before, after, query)
        if info["status"] == "inconsistent":
            self.pending = None
            self.last_answer = None
            self.last_thought = None
            return DialogueTurn(
                "d7_inconsistent",
                "예시들이 이동·반사 규칙과 맞지 않아 확정할 수 없습니다. 지금은 모르겠습니다.",
                task=D7_TASK, answer=None, ok=False,
            )
        answers = info["answer_candidates"]
        if len(answers) == 1:
            ans = D7_NAMES[answers[0]]
            thought = f"예시들로 미루어 질문 상태 {D7_NAMES[query]}의 답은 {ans} 하나입니다."
            self.pending = None
            self.last_answer, self.last_thought = ans, thought
            return DialogueTurn(
                "d7_verified_solved", f"<생각>{thought}</생각><답>{ans}</답>",
                task=D7_TASK, answer=ans, thought=thought, ok=True,
            )
        probe = info.get("probe_state")
        if probe is None:
            self.pending = None
            return DialogueTurn(
                "d7_insufficient",
                "예시가 부족하지만 질문할 미관찰 상태가 없습니다. 지금은 모르겠습니다.",
                task=D7_TASK, answer=None, ok=False,
            )
        self.pending = PendingDihedralEvidence(tuple(before), tuple(after), query)
        self.last_answer = None
        self.last_thought = None
        choices = " / ".join(D7_NAMES[a] for a in answers)
        reply = (
            f"예시 하나만으로는 질문의 답을 하나로 정할 수 없습니다. 가능한 답은 {choices}입니다. "
            f"예를 들어 '{D7_NAMES[probe]} 다음에는 무엇이 되는지'를 알려주세요."
        )
        return DialogueTurn(
            "d7_ambiguous", reply, task=D7_TASK, answer=None, ok=None, pending_partial=True,
        )

    def _parse_followup(self, text: str):
        body = re.sub(r"^(?:추가\s*)?예시\s*\d*\s*[:：]\s*", "", text.strip())
        if "→" not in body:
            return None
        left, right = [p.strip(" .,!?\n\t") for p in body.split("→", 1)]
        name_to_id = {name: i for i, name in enumerate(D7_NAMES)}
        try:
            return name_to_id[left], name_to_id[right]
        except KeyError:
            return None

    def _solve(self, text: str) -> DialogueTurn:
        try:
            before, after, query = parse_d7_prompt(text)
        except (ValueError, KeyError) as exc:
            return DialogueTurn("parse_error", f"D7 prompt를 해석하지 못했습니다: {exc}")
        if len(before) < 2:
            return self._partial_turn(before, after, query)
        tokens = torch.tensor([encode_episode(before, after, query, 7)])
        preds = []
        with torch.inference_mode():
            for model in self.models:
                preds.append(int(model(tokens)[0].argmax()))
        counts = [preds.count(s) for s in set(preds)]
        max_count = max(counts)
        majority = max(set(preds), key=preds.count)
        answer = D7_NAMES[majority]
        agree = " / ".join(str(p) for p in preds)
        if self.fallback:
            info = self._candidate_info(before, after, query)
            exact_answers = info.get("answer_candidates", [])
            if info["status"] == "decided" and len(exact_answers) == 1:
                exact = int(exact_answers[0])
                exact_answer = D7_NAMES[exact]
                if max_count >= self.threshold and majority == exact:
                    thought = (
                        f"wide seed 3개의 예측 {agree} 중 {max_count}개가 {exact_answer}에 동의했고 "
                        "D₇ 후보열거도 같은 답을 확인했습니다."
                    )
                    self.last_answer, self.last_thought = exact_answer, thought
                    return DialogueTurn(
                        "d7_consensus_solved", f"<생각>{thought}</생각><답>{exact_answer}</답>",
                        task=D7_TASK, answer=exact_answer, thought=thought,
                        ok=bool(max_count == 3),
                    )
                thought = (
                    f"신경 합의가 약하거나 일치하지 않아 D₇ 후보열거로 검증했습니다. "
                    f"유일한 후보의 질문 답은 {exact_answer}입니다. "
                    f"(seed 예측 {agree}, 최대 동의 {max_count}/3)"
                )
                self.last_answer, self.last_thought = exact_answer, thought
                return DialogueTurn(
                    "d7_verified_solved", f"<생각>{thought}</생각><답>{exact_answer}</답>",
                    task=D7_TASK, answer=exact_answer, thought=thought, ok=True,
                )
            if info["status"] == "inconsistent":
                self.last_answer = None
                self.last_thought = f"seed 예측 {agree}, D₇ 후보 일치 없음"
                return DialogueTurn(
                    "d7_inconsistent",
                    "예시들이 이동·반사 규칙과 맞지 않아 확정할 수 없습니다. 지금은 모르겠습니다.",
                    task=D7_TASK, answer=None, thought=self.last_thought, ok=False,
                )
            self.last_answer = None
            self.last_thought = f"seed 예측 {agree}, D₇ 후보 다수"
            return DialogueTurn(
                "d7_ambiguous",
                "예시만으로 후보가 하나로 정해지지 않습니다. 예시를 더 주세요. 지금은 모르겠습니다.",
                task=D7_TASK, answer=None, thought=self.last_thought, ok=False,
                pending_partial=True,
            )
        if max_count < self.threshold:
            self.last_answer = None
            self.last_thought = f"seed 예측: {agree} · 최대 동의 {max_count}/3"
            reply = (
                f"모델들의 예측이 일치하지 않습니다(최대 동의 {max_count}/3). "
                "답을 확정할 수 없습니다. 지금은 모르겠습니다."
            )
            return DialogueTurn(
                "d7_abstain", reply, task=D7_TASK, answer=None,
                thought=self.last_thought, ok=False,
            )
        thought = f"wide seed 3개의 예측 {agree} 중 {max_count}개가 {answer}에 동의했습니다."
        self.last_answer = answer
        self.last_thought = thought
        completion = f"<생각>{thought}</생각><답>{answer}</답>"
        return DialogueTurn(
            "d7_consensus_solved", completion, task=D7_TASK,
            answer=answer, thought=thought, ok=bool(max_count == 3),
        )

    def handle(self, message: str) -> DialogueTurn:
        text = (message or "").strip()
        self.last_tool_call = None
        self.last_tool_result = None
        if not text:
            return DialogueTurn("empty", "한국어 메시지를 보내주세요. '도와줘'로 형식을 볼 수 있습니다.")
        if any(w in text for w in ("초기화", "리셋")):
            self.last_answer = self.last_thought = None
            self.pending = None
            self.tool_events = []
            return DialogueTurn("reset", "D7 대화 문맥을 초기화했습니다.")
        if any(w in text for w in ("도와줘", "도움", "형식 알려")):
            return DialogueTurn("help", self._help())
        if any(w in text for w in ("왜", "어떻게 알았", "근거")) and self.last_thought:
            reply = f"생각: {self.last_thought}\n답: {self.last_answer}" if self.last_answer else self.last_thought
            return DialogueTurn(
                "explain", reply, task=D7_TASK, answer=self.last_answer,
                thought=self.last_thought, ok=bool(self.last_answer),
            )
        if "답만" in text and self.last_answer is not None:
            return DialogueTurn("repeat_answer", self.last_answer, task=D7_TASK,
                                answer=self.last_answer, thought=self.last_thought, ok=True)
        if self.pending is not None:
            demo = self._parse_followup(text)
            if demo is not None:
                p = self.pending
                before = p.demo_before + (demo[0],)
                after = p.demo_after + (demo[1],)
                info = self._candidate_info(before, after, p.query_state)
                if info["status"] == "inconsistent":
                    return DialogueTurn(
                        "d7_inconsistent",
                        "추가하신 예시가 현재 후보와 맞지 않습니다. 이전 예시들은 그대로 기억하고 있습니다. "
                        "예시를 다시 확인해 주세요.",
                        task=D7_TASK, ok=False, pending_partial=True,
                    )
                return self._partial_turn(before, after, p.query_state)
        if looks_like_d7_prompt(text):
            return self._solve(text)
        return DialogueTurn(
            "unsupported",
            "이 관리자는 D7 이동·반사 규칙 대화만 합니다. '도와줘'로 형식을 확인해 주세요.",
        )


__all__ = [
    "D7_NAMES", "D7_TASK", "PendingDihedralEvidence", "make_d7_prompt", "parse_d7_prompt",
    "looks_like_d7_prompt", "DihedralConsensusDialogue",
]
