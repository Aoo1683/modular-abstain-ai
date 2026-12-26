from pathlib import Path

from hangul_core.korean_induction_dialogue import KoreanInductionDialogue
from hangul_core.korean_permutation_induction import (
    STATE_NAMES,
    make_korean_prompt,
    parse_korean_prompt,
    prompt_from_tokens,
    state_names_for,
)
from hangul_core.permutation_evidence import analyze_partial_permutation
from hangul_core.permutation_induction import (
    build_permutation_episodes,
    build_sampled_permutation_episodes,
    permutation_split,
)


ROOT = Path(__file__).resolve().parents[1]


def test_n6_korean_prompt_roundtrip_and_answer():
    _tr, te = permutation_split(n_states=6, train_count=600)
    episodes = build_sampled_permutation_episodes(te, n_states=6, orders_per_pair=1, seed=202)
    dialogue = KoreanInductionDialogue.from_checkpoints()
    state6 = ("빨강", "파랑", "노랑", "초록", "보라", "하양")
    assert "하양" in state6
    for e in episodes[:100]:
        prompt = prompt_from_tokens(e.tokens, n_states=6)
        assert parse_korean_prompt(prompt, n_states=6).tokens == e.tokens
        turn = dialogue.handle(prompt)
        assert turn.intent == "permutation_solved" and turn.task == "korean_permutation_induction_n6"
        assert turn.answer == state6[e.target] and turn.ok
        assert "<생각>" in turn.reply and "<답>" in turn.reply


def test_n5_dialogue_followups_and_inconsistent_abstention():
    _tr, te = permutation_split(n_states=5, train_count=96)
    episodes = build_permutation_episodes(te, n_states=5)
    dialogue = KoreanInductionDialogue.from_checkpoints()
    prompt = prompt_from_tokens(episodes[0].tokens, n_states=5)
    first = dialogue.handle(prompt)
    assert first.intent == "permutation_solved" and first.answer == STATE_NAMES[episodes[0].target]
    assert dialogue.handle("왜?").intent == "explain"
    assert dialogue.handle("답만").answer == first.answer
    assert dialogue.handle("다시 풀어줘").intent == "repeat_solution"
    dialogue.handle("초기화")
    assert dialogue.handle("왜?").intent == "no_context"
    # Same input twice with conflicting outputs: local consistency fails → abstain.
    bad = "규칙을 예시로 알려줄게.\n예시: 빨강→파랑, 빨강→노랑, 노랑→초록, 초록→보라\n질문: 보라 다음은?\n"
    t = dialogue.handle(bad)
    assert t.intent == "permutation_inconsistent" and t.answer is None and t.ok is False


def test_collision_output_is_rejected_and_confidence_is_reported():
    dialogue = KoreanInductionDialogue.from_checkpoints()
    # Distinct inputs, duplicate output: impossible for a permutation.
    bad = (
        "규칙을 예시로 알려줄게.\n"
        "예시: 빨강→파랑, 파랑→파랑, 노랑→초록, 초록→보라\n"
        "질문: 보라 다음은?\n"
    )
    t = dialogue.handle(bad)
    assert t.intent == "permutation_inconsistent" and t.answer is None and t.ok is False
    _tr, te = permutation_split(n_states=5, train_count=96)
    e = build_permutation_episodes(te, n_states=5)[0]
    ans = dialogue.systems[5].answer(prompt_from_tokens(e.tokens, n_states=5))
    assert ans.ok and 0.0 <= ans.confidence <= 1.0


def test_partial_dialogue_asks_probe_then_resolves():
    names = state_names_for(5)
    perm = (2, 4, 0, 3, 1)
    q = 4
    demo_in = (0, 1, 2)
    prompt = "상태 수: 5\n" + make_korean_prompt(
        demo_in, tuple(perm[s] for s in demo_in), q, state_names=names
    )
    d = KoreanInductionDialogue.from_checkpoints()
    t = d.handle(prompt)
    assert t.intent == "permutation_ambiguous" and t.pending_partial
    assert d.pending_partial is not None and d.pending_partial.query_state == q
    st = analyze_partial_permutation(d.pending_partial.demo_before, d.pending_partial.demo_after, q, 5)
    assert st.status == "ambiguous" and st.probe_state is not None
    u = st.probe_state
    t = d.handle(f"{names[u]}→{names[perm[u]]}")
    assert t.intent == "permutation_solved" and t.answer == names[perm[q]]
    assert d.pending_partial is None and "<생각>" in t.reply and "<답>" in t.reply


def test_partial_dialogue_repeats_probes_when_fewer_examples():
    names = state_names_for(6)
    perm = (3, 0, 5, 2, 1, 4)
    q = 4
    demo_in = (0, 1, 2)
    prompt = "상태 수: 6\n" + make_korean_prompt(
        demo_in, tuple(perm[s] for s in demo_in), q, state_names=names
    )
    d = KoreanInductionDialogue.from_checkpoints()
    d.handle(prompt)
    steps = 0
    while d.pending_partial is not None:
        ctx = d.pending_partial
        st = analyze_partial_permutation(ctx.demo_before, ctx.demo_after, q, 6)
        assert st.status == "ambiguous" and st.probe_state is not None
        u = st.probe_state
        t = d.handle(f"{names[u]}→{names[perm[u]]}")
        steps += 1
        assert steps <= 3
    assert steps == 2 and t.intent == "permutation_solved" and t.answer == names[perm[q]]
