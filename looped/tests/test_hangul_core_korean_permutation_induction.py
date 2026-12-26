from pathlib import Path

from hangul_core.korean_permutation_induction import (
    STATE_NAMES,
    KoreanPermutationInductionSystem,
    parse_korean_prompt,
    prompt_from_tokens,
)
from hangul_core.permutation_induction import build_permutation_episodes, permutation_split


ROOT = Path(__file__).resolve().parents[1]


def test_korean_prompt_roundtrip_for_n5_test_episodes():
    _train, test_perms = permutation_split(n_states=5, train_count=96)
    test = build_permutation_episodes(test_perms, n_states=5)
    assert len(test) == 14400
    for e in test[:200]:
        prompt = prompt_from_tokens(e.tokens)
        assert prompt.startswith("규칙을 예시로 알려줄게.")
        assert "예시:" in prompt and "질문:" in prompt
        parsed = parse_korean_prompt(prompt)
        assert parsed.tokens == e.tokens
        assert parsed.query_state == e.query_state
        assert parsed.demo_before == tuple(int(e.tokens[i]) for i in range(0, len(e.tokens) - 1, 2))
        assert all(name in prompt for name in [STATE_NAMES[parsed.query_state]])


def test_korean_wrapped_n5_model_predicts_heldout_permutations():
    system = KoreanPermutationInductionSystem.from_checkpoint(
        ROOT / "results/hangul_core/e23_permutation_induction_n5/seed0.pt"
    )
    _train, test_perms = permutation_split(n_states=5, train_count=96)
    test = build_permutation_episodes(test_perms, n_states=5)
    for e in test[::600]:
        prompt = prompt_from_tokens(e.tokens)
        ans = system.answer(prompt)
        assert ans.answer == STATE_NAMES[e.target]
        assert ans.ok and ans.completion.endswith(f"<답>{ans.answer}</답>")
