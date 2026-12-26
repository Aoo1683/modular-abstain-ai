from hangul_core.data import load_color_benchmark
from hangul_core.korean_permutation_induction import prompt_from_tokens
from hangul_core.permutation_induction import build_permutation_episodes, permutation_split
from hangul_core.unified_dialogue import UnifiedDialogueManager
from types import SimpleNamespace


def test_unified_router_switches_surfaces_and_resets_both():
    u = UnifiedDialogueManager.from_default_checkpoints()
    e = load_color_benchmark(style="compact", train_per_length=48, eval_per_answer=16).id_eval[0]
    t = u.handle(e.prompt)
    assert t.intent == "solve" and u.active == "main"
    assert u.handle("왜 그렇게 됐어?").intent == "explain" and u.active == "main"
    _tr, te = permutation_split(n_states=5, train_count=96)
    e5 = build_permutation_episodes(te, n_states=5)[0]
    t = u.handle(prompt_from_tokens(e5.tokens, n_states=5))
    assert t.intent == "permutation_solved" and u.active == "korean"
    assert u.handle("왜?").task == "korean_permutation_induction_n5"
    t = u.handle("초기화")
    assert t.intent == "reset" and u.active is None
    assert u.main.last_answer is None and u.korean.last is None
    t = u.handle("색 규칙 문제 내줘")
    assert t.intent == "quiz" and u.main.pending_quiz is not None
    assert u.handle("모르겠어").intent == "reveal_quiz"


def test_unified_router_keeps_partial_followup_in_korean_dialogue():
    u = UnifiedDialogueManager.from_default_checkpoints()
    partial = (
        "상태 수: 5\n규칙을 예시로 알려줄게.\n"
        "예시: 빨강→노랑, 파랑→보라, 노랑→빨강\n질문: 보라 다음은?\n"
    )
    t = u.handle(partial)
    assert t.intent == "permutation_ambiguous" and u.active == "korean"
    t = u.handle("초록→초록")
    assert t.intent == "permutation_solved" and t.answer == "파랑" and u.korean.pending_partial is None


def test_unified_router_routes_d7_and_keeps_its_followup():
    u = UnifiedDialogueManager.from_default_checkpoints()
    prompt = (
        "이동·반사 규칙을 예시로 알려줄게.\n상태 수: 7\n"
        "예시: 해→달, 달→별\n질문: 해 다음은?\n"
    )
    t = u.handle(prompt)
    assert t.intent in {"d7_consensus_solved", "d7_verified_solved"}
    assert u.active == "d7" and t.answer == "달"
    assert u.handle("왜?").task == "korean_dihedral_induction"
    u.handle("초기화")
    assert u.active is None and u.d7.last_answer is None


def test_unified_adopts_affine_and_d7_candidate_tool_traces():
    u = UnifiedDialogueManager.from_default_checkpoints()
    affine = (
        "일차 규칙을 예시로 알려줄게.\n상태 수: 7\n"
        "예시: 일→삼, 사→오\n질문: 이 다음은?\n"
    )
    assert u.handle(affine).intent == "affine_solved"
    assert u.last_tool_call is not None
    assert u.last_tool_call.name == "affine_candidate_search"
    assert u.affine.tool_events and u.tool_events
    d7 = (
        "이동·반사 규칙을 예시로 알려줄게.\n상태 수: 7\n"
        "예시: 해→달, 달→별\n질문: 해 다음은?\n"
    )
    assert u.handle(d7).answer == "달"
    assert u.last_tool_call is not None
    assert u.last_tool_call.name == "dihedral_candidate_search"
    assert u.d7.tool_events and len(u.tool_events) >= 2


def test_unified_adopts_korean_permutation_candidate_tool_trace():
    u = UnifiedDialogueManager.from_default_checkpoints()
    prompt = (
        "상태 수: 5\n규칙을 예시로 알려줄게.\n"
        "예시: 빨강→파랑, 파랑→노랑, 노랑→초록\n질문: 보라 다음은?\n"
    )
    t = u.handle(prompt)
    assert t.intent == "permutation_ambiguous" and u.active == "korean"
    assert u.last_tool_call is not None
    assert u.last_tool_call.name == "permutation_candidate_search"
    assert u.korean.tool_events and u.tool_events
    t2 = u.handle("초록→보라")
    assert t2.intent == "permutation_solved" and t2.answer == "빨강"


FULL_N5_PROMPT = (
    "상태 수: 5\n규칙을 예시로 알려줄게.\n"
    "예시: 빨강→파랑, 파랑→노랑, 노랑→초록, 초록→보라\n질문: 보라 다음은?\n"
)


def test_full_evidence_permutation_is_verified_by_candidate_tool():
    u = UnifiedDialogueManager.from_default_checkpoints()
    t = u.handle(FULL_N5_PROMPT)
    assert t.intent == "permutation_solved" and t.answer == "빨강" and t.ok
    assert u.last_tool_call is not None
    assert u.last_tool_call.name == "permutation_candidate_search"
    assert u.korean.tool_events and u.tool_events


def test_full_evidence_neural_failure_falls_back_to_candidate_answer():
    u = UnifiedDialogueManager.from_default_checkpoints()
    original = u.korean.systems[5]

    class _FailSystem:
        def answer(self, canonical):
            return SimpleNamespace(ok=False)

    u.korean.systems[5] = _FailSystem()
    try:
        t = u.handle(FULL_N5_PROMPT)
    finally:
        u.korean.systems[5] = original
    assert t.intent == "permutation_solved" and t.answer == "빨강" and t.ok


def test_unified_single_toolbox_is_shared_by_all_dialogues():
    from hangul_core.tools import ToolCall
    from hangul_core.tool_sequence_composer import TOOL_NAMES

    u = UnifiedDialogueManager.from_default_checkpoints()
    assert u.toolseq.registry is u.tools
    assert u.toolseq.composer.registry is u.tools
    assert u.affine.tools is u.tools and u.d7.tools is u.tools
    assert u.korean.tools is u.tools and u.program.tools is u.tools
    assert u.program.promoter.registry is u.tools
    assert all(n in u.tools.names() for n in TOOL_NAMES)
    r = u.tools.call(ToolCall("seq_add1", {"x": 0}))
    assert r.ok and r.output == "1"


def test_unified_trace_has_common_schema_and_wall_clock_latency():
    u = UnifiedDialogueManager.from_default_checkpoints()
    e = load_color_benchmark(style="compact", train_per_length=48, eval_per_answer=16).id_eval[0]
    t = u.handle(e.prompt)
    assert t.intent == "solve"
    required = {"seq", "turn", "kind", "source", "name", "status",
                "latency_ms", "cost_units", "details"}
    assert u.trace and all(required <= set(r) for r in u.trace)
    assert [r["seq"] for r in u.trace] == list(range(len(u.trace)))
    assert "tool_call" in {r["kind"] for r in u.trace}
    lats = [r["latency_ms"] for r in u.trace if r["source"] == "registry_call"]
    assert lats and all(x >= 0 for x in lats)
    summary = u.trace_turns[-1]
    assert summary["tool_call_count"] == len(lats) and summary["latency_ms"] >= 0
    assert summary["tool_call_latency_ms"] >= 0
    assert u.trace_summary()["n_events"] == len(u.trace)
