from hangul_core.affine_dialogue import AFFINE_NAMES, AffineInductionDialogue, make_affine_prompt
from hangul_core.affine_evidence import affine_probe_state
from hangul_core.unified_dialogue import UnifiedDialogueManager


def test_affine_dialogue_full_and_probe_flow():
    a, b = 2, 3
    x1, x2, q = 1, 4, 5
    prompt = make_affine_prompt((x1, x2), ((a * x1 + b) % 7, (a * x2 + b) % 7), q)
    d = AffineInductionDialogue()
    t = d.handle(prompt)
    assert t.intent == "affine_solved" and t.answer == AFFINE_NAMES[(a * q + b) % 7]
    # One demo with unseen query: ambiguous, then one probe resolves.
    q2 = 3
    p1 = make_affine_prompt((x1,), ((a * x1 + b) % 7,), q2)
    d = AffineInductionDialogue()
    t = d.handle(p1)
    assert t.intent == "affine_ambiguous" and d.pending is not None
    u = affine_probe_state((x1,), q2, 7)
    t = d.handle(f"{AFFINE_NAMES[u]}→{AFFINE_NAMES[(a * u + b) % 7]}")
    assert t.intent == "affine_solved" and t.answer == AFFINE_NAMES[(a * q2 + b) % 7]
    bad = "일차 규칙을 예시로 알려줄게.\n상태 수: 7\n예시: 일→이, 일→삼\n질문: 삼 다음은?\n"
    t = AffineInductionDialogue().handle(bad)
    assert t.intent == "affine_inconsistent" and t.answer is None and t.ok is False


def test_unified_router_sends_affine_prompt_to_affine_dialogue():
    u = UnifiedDialogueManager.from_default_checkpoints()
    prompt = "일차 규칙을 예시로 알려줄게.\n상태 수: 7\n예시: 일→삼, 사→오\n질문: 이 다음은?\n"
    t = u.handle(prompt)
    assert t.intent == "affine_solved" and u.active == "affine"
    assert t.answer in AFFINE_NAMES
    assert "일차함수 규칙 귀납" in u.handle("도와줘").reply
    u.handle("초기화")
    assert u.affine.last_answer is None and u.affine.pending is None and u.active is None
