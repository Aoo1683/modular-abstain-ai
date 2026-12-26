from pathlib import Path

import pytest

from hangul_core.box_data import load_box_benchmark
from hangul_core.bracket_data import load_bracket_benchmark
from hangul_core.branch_data import load_branch_benchmark
from hangul_core.data import load_color_benchmark
from hangul_core.dialogue import LimitedDialogueManager
from hangul_core.number_data import load_number_benchmark


@pytest.fixture(scope="module")
def manager():
    m = LimitedDialogueManager.from_default_checkpoints()
    yield m
    m.handle("초기화")


def _reset(manager):
    assert manager.handle("초기화").intent == "reset"


def test_solve_explain_repeat_and_reset(manager):
    _reset(manager)
    e = load_color_benchmark(style="compact", train_per_length=48, eval_per_answer=16).id_eval[0]
    t = manager.handle(e.prompt)
    assert t.intent == "solve" and t.task == "color_rewrite" and t.ok
    assert e.answer in t.reply
    thought = t.thought
    t = manager.handle("왜 그렇게 됐어?")
    assert t.intent == "explain" and thought in t.reply
    t = manager.handle("답만 말해줘")
    assert t.intent == "repeat_answer" and e.answer in t.reply
    t = manager.handle("다시 풀어줘")
    assert t.intent == "resolve" and e.answer in t.reply
    t = manager.handle("초기화")
    assert t.intent == "reset" and manager.last_answer is None
    assert manager.handle("왜?").intent == "no_context"


def test_auto_detect_all_five_tasks_in_both_styles(manager):
    cases = [
        ("color_rewrite", load_color_benchmark(style="compact", train_per_length=48, eval_per_answer=16)),
        ("color_rewrite", load_color_benchmark(style="natural", train_per_length=48, eval_per_answer=16)),
        ("box_move", load_box_benchmark(style="compact", train_per_length=48, eval_per_answer=16)),
        ("box_move", load_box_benchmark(style="natural", train_per_length=48, eval_per_answer=16)),
        ("color_branch", load_branch_benchmark(style="compact")),
        ("color_branch", load_branch_benchmark(style="natural")),
        ("number_mod10", load_number_benchmark(style="compact")),
        ("number_mod10", load_number_benchmark(style="natural")),
        ("bracket_depth", load_bracket_benchmark(style="compact")),
        ("bracket_depth", load_bracket_benchmark(style="natural")),
    ]
    for task, bm in cases:
        _reset(manager)
        turn = manager.handle(bm.id_eval[0].prompt)
        assert turn.intent == "solve", (task, bm.style, turn)
        assert turn.task == task and turn.ok


def test_quiz_correct_wrong_and_reveal(manager):
    _reset(manager)
    t = manager.handle("색 규칙 문제 내줘")
    assert t.intent == "quiz" and t.pending_quiz and manager.pending_quiz is not None
    expected = manager.pending_quiz.expected_answer
    t = manager.handle(f"정답은 {expected}이야")
    assert t.intent == "quiz_correct" and "맞아요" in t.reply
    assert manager.pending_quiz is None
    t = manager.handle("색 규칙 문제 내줘")
    assert t.intent == "quiz"
    t = manager.handle("정답은 완전히아니야")
    assert t.intent == "quiz_wrong" and manager.pending_quiz is not None
    t = manager.handle("모르겠어")
    assert t.intent == "reveal_quiz"
    assert manager.pending_quiz is None


def test_quiz_needs_task_help_and_unsupported_fallback(manager):
    _reset(manager)
    t = manager.handle("문제 내줘")
    assert t.intent == "quiz_need_task"
    t = manager.handle("수 연산 문제 내줘")
    assert t.intent == "quiz" and t.task == "number_mod10" and t.pending_quiz
    t = manager.handle("모르겠어")
    assert t.intent == "reveal_quiz"
    t = manager.handle("오늘 날씨 어때?")
    assert t.intent == "unsupported" and "아직" in t.reply
    t = manager.handle("도와줘")
    assert t.intent == "help" and "답만" in t.reply


def test_new_problem_replaces_pending_quiz_and_keeps_history(manager):
    _reset(manager)
    assert manager.handle("색 규칙 문제 내줘").intent == "quiz"
    assert manager.pending_quiz is not None
    e = load_number_benchmark(style="compact").id_eval[0]
    t = manager.handle(e.prompt)
    assert t.intent == "solve" and t.task == "number_mod10"
    assert manager.pending_quiz is None
    assert any(h["role"] == "user" for h in manager.history)
    assert manager.handle("답만").intent == "repeat_answer"


def test_ambiguous_short_branch_prompt_prefers_specific_branch_parse(manager):
    _reset(manager)
    e = load_branch_benchmark(style="compact").id_eval[1]
    t = manager.handle(e.prompt)
    assert t.intent == "solve" and t.task == "color_branch" and t.ok


def test_induction_dialogue_requests_more_evidence_then_resolves(manager):
    from hangul_core.induction_task import _prompt
    _reset(manager)
    k = manager.systems["color_rewrite"].knowledge
    prompt = _prompt(k, [0], [1], 2, 1)  # one ambiguous demo red→blue, query yellow
    t = manager.handle(prompt)
    assert t.intent == "induction_ambiguous" and t.pending_induction
    assert "예시를 하나 더" in t.reply and manager.pending_induction is not None
    t = manager.handle("파랑→노랑")
    assert t.intent == "induction_decided" and t.answer == "빨강"
    assert manager.pending_induction is None
