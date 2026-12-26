from hangul_core.seven_state_paraphrase import (
    PARAPHRASE_FAMILIES,
    canonicalize_paraphrase,
    detect_rule_families,
    parse_paraphrase_prompt,
    paraphrase_variants,
)
from hangul_core.unified_dialogue import UnifiedDialogueManager


def test_seven_state_paraphrase_roundtrip_for_four_families():
    before, after, q = (0, 1, 2), (1, 2, 3), 4
    for fam in PARAPHRASE_FAMILIES:
        for text in paraphrase_variants(fam, before, after, q):
            assert parse_paraphrase_prompt(text, fam) == (before, after, q)
            info = canonicalize_paraphrase(text)
            assert info is not None and info[0] == fam
            assert parse_paraphrase_prompt(info[1], fam) == (before, after, q)


def test_unified_routes_paraphrased_affine_prompt_to_affine_dialogue():
    u = UnifiedDialogueManager.from_default_checkpoints()
    # f(x)=x+1; 0->1,1->2; query 2 -> 3 (삼)
    text = paraphrase_variants("affine", (0, 1), (1, 2), 2)[2]
    t = u.handle(text)
    assert u.active == "affine"
    assert t.intent == "affine_solved" and t.answer == "삼"


def test_rule_family_detection_rejects_substring_false_positives():
    for sentence in (
        "이 문제는 일차적으로 접근해 보자.",
        "빛은 물체를 만나 반사될 수 있다.",
        "사람의 이동 수단이 다양해졌다.",
        "도구를 조합하는 연습을 했다.",
        "원자 단위의 규칙은 물리학에서 다룬다.",
    ):
        assert detect_rule_families(sentence) == ()


def test_unified_clarifies_when_two_rule_families_are_mixed():
    u = UnifiedDialogueManager.from_default_checkpoints()
    text = paraphrase_variants("affine", (0, 1), (1, 2), 2)[0]
    text += "\n참고: 이 규칙은 원자 규칙일 수도 있습니다."
    assert set(detect_rule_families(text)) == {"affine", "program"}
    assert canonicalize_paraphrase(text) is None
    t = u.handle(text)
    assert t.intent == "clarify_rule_family" and t.answer is None and t.ok is False
    assert u.active == "clarify"


def test_clarification_followup_resolves_the_pending_prompt():
    u = UnifiedDialogueManager.from_default_checkpoints()
    text = paraphrase_variants("affine", (0, 1), (1, 2), 2)[0]
    text += "\n참고: 이 규칙은 원자 규칙일 수도 있습니다."
    first = u.handle(text)
    assert first.intent == "clarify_rule_family"
    assert u.pending_clarification is not None
    still = u.handle("잘 모르겠어요")
    assert still.intent == "clarify_rule_family" and u.pending_clarification is not None
    answer = u.handle("일차함수")
    assert answer.intent == "affine_solved" and answer.answer == "삼"
    assert u.active == "affine" and u.pending_clarification is None


def test_query_extraction_prefers_the_state_before_다음_over_trailing_notes():
    text = paraphrase_variants("toolseq", (0, 1, 2), (2, 4, 6), 4)[1]
    text += "\n참고: 이 규칙은 원자 규칙일 수도 있습니다."
    assert parse_paraphrase_prompt(text, "toolseq") == ((0, 1, 2), (2, 4, 6), 4)
    assert canonicalize_paraphrase(text) is None  # both family markers present
