from types import SimpleNamespace

from hangul_core.data import load_color_benchmark
from hangul_core.dialogue import LimitedDialogueManager


def test_failed_verification_abstains_instead_of_presenting_answer():
    manager = LimitedDialogueManager.from_default_checkpoints()
    example = load_color_benchmark(
        style="compact", train_per_length=48, eval_per_answer=16
    ).id_eval[0]
    manager.systems["color_rewrite"].answer = lambda prompt: SimpleNamespace(
        ok=False,
        answer="절대확정오답",
        thought="검증에 실패한 생각 시도",
        verification=SimpleNamespace(issues=["강제 실패"]),
    )
    t = manager.handle(example.prompt)
    assert t.intent == "verification_failed"
    assert t.answer is None and t.ok is False
    assert "모르겠습니다" in t.reply and "확정할 수 없습니다" in t.reply
    assert "절대확정오답" not in t.reply
    assert manager.last_answer is None
    assert manager.handle("답만").intent == "no_context"
    # The failed attempt is remembered as failed, not as a confirmed answer.
    e = manager.handle("왜?")
    assert e.intent == "explain" and "통과하지 못했습니다" in e.reply
