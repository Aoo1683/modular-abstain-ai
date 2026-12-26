from hangul_core.korean_induction_dialogue import KoreanInductionDialogue
from hangul_core.korean_permutation_induction import encode_episode, state_names_for
from hangul_core.korean_permutation_paraphrase import (
    looks_like_korean_permutation_prompt,
    parse_flexible_korean_prompt,
)
from hangul_core.unified_dialogue import UnifiedDialogueManager


def _prose_prompt():
    return (
        "규칙 예시를 보여줄게요. 빨강은 노랑이 돼요, 파랑은 보라가 돼요, "
        "노랑은 빨강이 돼요, 초록은 초록이 돼요.\n"
        "그렇다면 보라 다음엔 뭐가 될까요?"
    )


def test_flexible_paraphrase_parser_reads_sentence_and_ascii_forms():
    perm = (2, 4, 0, 3, 1)
    n, parsed = parse_flexible_korean_prompt(_prose_prompt())
    assert n == 5 and parsed.demo_before == (0, 1, 2, 3)
    assert parsed.demo_after == perm[:4] and parsed.query_state == 4
    assert parsed.tokens == encode_episode(parsed.demo_before, parsed.demo_after, 4, 5)
    ascii_prompt = (
        "예시들: 빨강 -> 노랑; 파랑 -> 보라; 노랑 -> 빨강; 초록 -> 초록\n"
        "질문: 그럼 보라 다음엔 뭐가 돼?"
    )
    assert looks_like_korean_permutation_prompt(ascii_prompt)
    n2, p2 = parse_flexible_korean_prompt(ascii_prompt)
    assert n2 == 5 and p2.tokens == parsed.tokens
    assert not looks_like_korean_permutation_prompt("시작: 빨강\n규칙: 빨강↔노랑\n마지막 색은?")


def test_dialogue_and_router_handle_prose_paraphrase():
    d = KoreanInductionDialogue.from_checkpoints()
    t = d.handle(_prose_prompt())
    assert t.intent == "permutation_solved" and t.answer == state_names_for(5)[1]
    assert "<생각>" in t.reply and "<답>" in t.reply
    u = UnifiedDialogueManager.from_default_checkpoints()
    t = u.handle(_prose_prompt())
    assert t.intent == "permutation_solved" and u.active == "korean"
