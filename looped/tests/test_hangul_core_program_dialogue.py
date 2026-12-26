from hangul_core.affine_dialogue import AFFINE_NAMES
from hangul_core.atomic_program_induction import AtomicProgramInducer
from hangul_core.program_dialogue import make_program_prompt
from hangul_core.tools import ToolCall
from hangul_core.unified_dialogue import UnifiedDialogueManager


def _run_program_dialogue(u, target, before, query):
    turn = u.handle(make_program_prompt(before, [target.values[x] for x in before], query))
    for _ in range(8):
        if turn.intent != "program_ambiguous":
            break
        x = u.program.last_probe_state
        turn = u.handle(f"{AFFINE_NAMES[x]}→{AFFINE_NAMES[target.values[x]]}")
    return turn


def test_program_dialogue_probes_promotes_and_reuses_induced_tool():
    ind = AtomicProgramInducer(max_depth=3)
    target = next(h for h in ind.hypotheses if h.program == ("add3", "mul3", "sq"))
    u = UnifiedDialogueManager.from_default_checkpoints()
    turn = _run_program_dialogue(u, target, (4, 6), 3)
    assert turn.intent == "program_solved" and turn.answer == AFFINE_NAMES[target.values[3]]
    assert u.active == "program"
    name = u.program.last_promoted_name
    assert name is not None and name in u.tools.names()
    kinds = {e.get("kind") for e in u.tool_events}
    assert "program_query_proposal" in kinds and "program_promotion" in kinds
    q2 = 4
    t2 = u.handle(f"그 규칙으로 {AFFINE_NAMES[q2]} 다음은?")
    assert t2.intent == "induced_rule_applied"
    assert t2.answer == AFFINE_NAMES[target.values[q2]]
    assert u.last_tool_call is not None and u.last_tool_call.name == name
    assert "induced_rule_application" in {e.get("kind") for e in u.tool_events}
    u.handle("초기화")
    assert u.program.promoter.promoted == {} and u.tool_events == []
    assert u.tools.call(ToolCall(name, {"x": 0})).ok is False


def test_program_dialogue_abstains_when_only_query_state_can_distinguish():
    u = UnifiedDialogueManager.from_default_checkpoints()
    # identity function with two demos 0->0, 1->1; query 2.
    turn = u.handle(make_program_prompt((0, 1), (0, 1), 2))
    for _ in range(8):
        if turn.intent != "program_ambiguous":
            break
        x = u.program.last_probe_state
        turn = u.handle(f"{AFFINE_NAMES[x]}→{AFFINE_NAMES[x]}")
    assert turn.intent == "program_abstain" and turn.answer is None and turn.ok is False
    assert u.program.last_promoted_name is None
