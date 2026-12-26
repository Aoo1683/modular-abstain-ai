"""E13: scripted evaluation of the limited multi-turn Korean dialogue shell."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from .box_data import load_box_benchmark
from .bracket_data import load_bracket_benchmark
from .branch_data import load_branch_benchmark
from .data import load_color_benchmark
from .dialogue import LimitedDialogueManager
from .dialogue_intents import DialogueIntentClassifier
from .number_data import load_number_benchmark


QUIZ_PHRASES = {
    "color_rewrite": "색 규칙 문제 내줘",
    "box_move": "상자 이동 문제 내줘",
    "color_branch": "문 조건 문제 내줘",
    "number_mod10": "수 연산 문제 내줘",
    "bracket_depth": "괄호 깊이 문제 내줘",
}


def _benchmarks():
    return {
        "color_rewrite": load_color_benchmark(style="compact", train_per_length=48, eval_per_answer=16),
        "box_move": load_box_benchmark(style="compact", train_per_length=48, eval_per_answer=16),
        "color_branch": load_branch_benchmark(style="compact"),
        "number_mod10": load_number_benchmark(style="compact"),
        "bracket_depth": load_bracket_benchmark(style="compact"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--intent-classifier", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("results/hangul_core/e13_dialogue"))
    args = parser.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    classifier = (
        DialogueIntentClassifier.load(args.intent_classifier)
        if args.intent_classifier is not None else None
    )
    manager = LimitedDialogueManager.from_default_checkpoints(
        rng=random.Random(1234), intent_classifier=classifier
    )
    benches = _benchmarks()
    checks: list[dict[str, Any]] = []
    transcript: list[dict[str, Any]] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        checks.append({"name": name, "passed": bool(condition), "detail": detail})

    def say(message: str, *, record: bool = False) -> Any:
        turn = manager.handle(message)
        if record:
            transcript.append({"user": message, "intent": turn.intent, "reply": turn.reply})
        return turn

    for task, bm in benches.items():
        example = bm.id_eval[0]
        say("초기화")
        t = say(example.prompt, record=(task == "color_rewrite"))
        check(f"{task}: solve id prompt", t.intent == "solve" and t.task == task and t.ok, f"intent={t.intent}, ok={t.ok}")
        thought_turn = say("왜 그렇게 됐어?", record=(task == "color_rewrite"))
        check(f"{task}: explain after solve", thought_turn.intent == "explain" and t.thought in thought_turn.reply)
        a = say("답만 말해줘")
        check(f"{task}: repeat answer", a.intent == "repeat_answer" and str(example.answer) in a.reply)
        r = say("다시 풀어줘")
        check(f"{task}: re-solve last problem", r.intent == "resolve" and r.ok and str(example.answer) in r.reply)
        say("초기화")
        noctx = say("왜?")
        check(f"{task}: reset clears context", noctx.intent == "no_context")

        q = say(QUIZ_PHRASES[task], record=(task == "color_rewrite"))
        check(f"{task}: quiz starts", q.intent == "quiz" and q.pending_quiz and manager.pending_quiz is not None)
        pending = manager.pending_quiz
        assert pending is not None
        correct = say(f"정답은 {pending.expected_answer}이야", record=(task == "color_rewrite"))
        check(f"{task}: quiz correct answer", correct.intent == "quiz_correct" and "맞아요" in correct.reply)
        follow = say("왜?")
        check(f"{task}: quiz explanation", follow.intent == "explain" and pending.thought in follow.reply)
        _ = say(QUIZ_PHRASES[task])
        wrong = say("정답은 ㅁㅁㅁ")
        check(f"{task}: quiz wrong keeps pending", wrong.intent == "quiz_wrong" and wrong.pending_quiz)
        reveal = say("모르겠어")
        check(f"{task}: quiz reveal", reveal.intent == "reveal_quiz" and manager.pending_quiz is None)
        # A pending quiz is discarded when a full new problem arrives.
        _ = say(QUIZ_PHRASES[task])
        pending_before = manager.pending_quiz
        assert pending_before is not None
        replacement = bm.id_eval[1].prompt
        t2 = say(replacement)
        check(f"{task}: new full problem supersedes quiz", t2.intent == "solve" and t2.task == task and manager.pending_quiz is None)
        say("초기화")
        t3 = say("왜?")
        check(f"{task}: reset after quiz clears context", t3.intent == "no_context")

    # Chit-chat controls and unsupported-domain refusal.
    say("초기화")
    t = say("안녕")
    check("greeting", t.intent == "greeting")
    t = say("도와줘")
    check("help text", t.intent == "help" and "답만" in t.reply and "해" in t.reply)
    t = say("과제 목록 보여줘")
    check("task listing", t.intent == "list_tasks" and all(k in t.reply for k in ("색 규칙", "상자 이동", "문 조건", "수 연산", "괄호 깊이")))
    t = say("오늘 날씨 어때?")
    check("unsupported question refusal", t.intent == "unsupported" and "아직" in t.reply)
    t = say("문제 내줘")
    check("quiz without active task asks which task", t.intent == "quiz_need_task")

    passed = sum(1 for c in checks if c["passed"])
    summary = {
        "experiment": "hangul_core_e13_limited_multi_turn_dialogue",
        "kind": "deterministic dialogue-state prototype (not a learned dialogue model)",
        "intent_classifier": str(args.intent_classifier) if args.intent_classifier else None,
        "n_checks": len(checks),
        "n_passed": passed,
        "pass_rate": passed / len(checks) if checks else 0.0,
        "checks": checks,
        "sample_transcript": transcript,
        "what_it_does": [
            "auto-detects the task from a pasted compact/natural prompt (five tasks)",
            "keeps last task, prompt, answer, thought, verification status across turns",
            "answers 왜? / 답만 / 다시 풀어줘 from that state without any external memory",
            "can issue a per-task quiz, check a typed answer, give feedback, reveal on 모르겠어",
            "supports 초기화, 도와줘, 과제 목록, 인사 and refuses out-of-scope questions",
        ],
        "limitations": [
            "intent routing is keyword/regex based, not a learned dialogue model",
            "the only supported problems are the benchmark-style prompts of five synthetic tasks",
            "no open-domain knowledge, no free-form response generation, no long-term/persona memory",
            "corrections are conversational only; arbitrary prompt editing is not supported",
            "the bracket-depth demo core is the E12 GRU seed0 and inherits its OOD limitations",
        ],
    }
    path = out_dir / "summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {path}")
    print(json.dumps({"n_checks": len(checks), "n_passed": passed, "pass_rate": summary["pass_rate"]}, ensure_ascii=False))
    if passed != len(checks):
        print("FAILED CHECKS:")
        for c in checks:
            if not c["passed"]:
                print(c)


if __name__ == "__main__":
    main()
