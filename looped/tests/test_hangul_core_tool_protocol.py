from hangul_core.box_data import load_box_benchmark
from hangul_core.bracket_data import load_bracket_benchmark
from hangul_core.dialogue import DialogueTurn, LimitedDialogueManager
from hangul_core.tools import ToolCall, ToolResult, ToolSelector, build_default_registry
from hangul_core.unified_dialogue import UnifiedDialogueManager


def test_exact_task_solver_box_and_unknown_tool():
    u = UnifiedDialogueManager.from_default_checkpoints()
    e = load_box_benchmark(style="compact", train_per_length=48, eval_per_answer=16).ood_eval[0]
    r = u.tools.call(ToolCall("exact_task_solver", {"task": "box_move", "prompt": e.prompt}))
    assert r.ok and r.output == str(e.answer)
    r_bad = u.tools.call(ToolCall("no_such_tool", {}))
    assert not r_bad.ok and r_bad.output is None and "unknown tool" in (r_bad.error or "")


def test_verification_failure_emits_tool_call_and_uses_tool_answer():
    u = UnifiedDialogueManager.from_default_checkpoints()
    bm = load_bracket_benchmark(style="compact")
    failed = None
    for e in bm.ood_eval:
        if not u.main.systems["bracket_depth"].answer(e.prompt).ok:
            failed = e
            break
    assert failed is not None
    t = u.handle(failed.prompt)
    assert t.intent == "tool_answer" and t.answer == str(failed.answer) and t.ok
    assert u.last_tool_call is not None and u.last_tool_call.name == "exact_task_solver"
    assert u.last_tool_call.arguments["task"] == "bracket_depth"
    assert u.last_tool_result is not None and u.last_tool_result.ok
    sq = u.last_self_question
    assert sq is not None and sq.status == "solved" and sq.answer == str(failed.answer)
    assert len(sq.attempts) == 1 and sq.attempts[0].method == "exact_task_solver"
    assert sq.termination == "singleton_union"
    assert "외부 도구" in t.reply and "모르겠습니다" in t.reply
    assert len(u.tool_events) == 1
    assert u.tool_events[0]["call"]["name"] == "exact_task_solver"
    assert u.tool_events[0]["next_intent"] == "tool_answer"
    # A normal verified prompt should not call a tool.
    u.handle("초기화")
    assert u.tool_events == []
    normal = next(e for e in bm.ood_eval if u.main.systems["bracket_depth"].answer(e.prompt).ok)
    t = u.handle(normal.prompt)
    assert t.intent == "solve"
    assert u.last_tool_call is not None and u.last_tool_call.name == "exact_task_solver"
    assert u.tool_events[-1]["next_intent"] == "solve_cross_verified"


def test_tool_selector_names_and_candidate_search_tool_details():
    names = {
        ToolSelector.select("main_verification_failed", task="t", prompt="p").name,
        ToolSelector.select("affine_partial", demo_before=[1], demo_after=[2], query=3).name,
        ToolSelector.select("dihedral_partial", demo_before=[1], demo_after=[2], query=3).name,
        ToolSelector.select(
            "permutation_partial", n_states=5, demo_before=[0], demo_after=[1], query=2
        ).name,
    }
    assert names == {
        "exact_task_solver", "affine_candidate_search",
        "dihedral_candidate_search", "permutation_candidate_search",
    }
    m = LimitedDialogueManager.from_default_checkpoints()
    reg = build_default_registry(m.systems)
    cand = reg.call(ToolSelector.select(
        "affine_partial", demo_before=[1], demo_after=[5], query=2
    ))
    assert cand.details["status"] in {"ambiguous", "decided"}
    assert len(reg.names()) == 4


def test_main_answer_cross_verification_corrects_a_wrong_neural_answer():
    u = UnifiedDialogueManager.from_default_checkpoints()
    e = load_box_benchmark(style="compact", train_per_length=48, eval_per_answer=16).ood_eval[0]
    wrong = DialogueTurn("solve", "가짜 신경답", task="box_move", answer="틀린답", ok=True)
    out = u._verify_main_answer(e.prompt, wrong)
    assert out.intent == "verified_correction"
    assert out.answer == str(e.answer) and out.ok
    assert u.tool_events[-1]["next_intent"] == "verified_correction"
    assert u.main.last_answer == str(e.answer)


def test_synthetic_verification_failure_box_uses_self_questioning_loop():
    u = UnifiedDialogueManager.from_default_checkpoints()
    e = load_box_benchmark(style="compact", train_per_length=48, eval_per_answer=16).ood_eval[1]
    fake = DialogueTurn("verification_failed", "injected", task="box_move", answer=None, ok=False)
    turn = u._tool_after_verification_failure(e.prompt, fake)
    assert turn.intent == "tool_answer" and turn.answer == str(e.answer)
    sq = u.last_self_question
    assert sq is not None and sq.status == "solved" and len(sq.attempts) == 1
    assert sq.attempts[0].method == "exact_task_solver"
    assert sq.termination == "singleton_union"


def test_solver_outage_fails_closed_without_answer():
    u = UnifiedDialogueManager.from_default_checkpoints()
    bm = load_bracket_benchmark(style="compact")
    failed = next(
        e for e in bm.ood_eval
        if not u.main.systems["bracket_depth"].answer(e.prompt).ok
    )
    original = u.tools._tools["exact_task_solver"]
    u.tools.register(
        "exact_task_solver", original[0],
        lambda arguments: ToolResult(False, error="simulated outage"),
    )
    try:
        t = u.handle(failed.prompt)
    finally:
        u.tools._tools["exact_task_solver"] = original
    assert t.intent == "tool_failed" and t.answer is None and t.ok is False
    sq = u.last_self_question
    assert sq is not None and sq.status == "needs_probe"
    assert sq.termination == "no_surviving_hypotheses"
    assert len(sq.attempts) == 1 and sq.attempts[0].status == "inconsistent"
    restored = u.handle(failed.prompt)
    assert restored.intent == "tool_answer" and restored.answer == str(failed.answer)


def test_tool_failed_offers_probe_recovery_and_retry_succeeds():
    u = UnifiedDialogueManager.from_default_checkpoints()
    bm = load_bracket_benchmark(style="compact")
    failed = next(
        e for e in bm.ood_eval
        if not u.main.systems["bracket_depth"].answer(e.prompt).ok
    )
    original = u.tools._tools["exact_task_solver"]
    u.tools.register(
        "exact_task_solver", original[0],
        lambda arguments: ToolResult(False, error="simulated outage"),
    )
    try:
        t = u.handle(failed.prompt)
    finally:
        u.tools._tools["exact_task_solver"] = original
    assert t.intent == "tool_failed" and t.answer is None
    assert "대안 질문(probe)" in t.reply and "복구 경로" in t.reply
    rec = u.last_recovery
    assert rec is not None and rec["task"] == "bracket_depth" and rec["text"] == failed.prompt.strip()
    assert u.pending_recovery is rec
    t2 = u.handle("다시 시도")
    assert t2.intent == "tool_answer" and t2.answer == str(failed.answer)
    assert u.pending_recovery is None
