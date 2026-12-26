import random
from itertools import product

from hangul_core.affine_dialogue import AFFINE_NAMES
from hangul_core.tool_sequence_composer import TOOL_NAMES, build_unary_tool_registry
from hangul_core.tool_sequence_dialogue import ToolSequenceDialogue, make_sequence_prompt
from hangul_core.tools import ToolCall
from hangul_core.unified_dialogue import UnifiedDialogueManager


def _values(reg, seq):
    out = []
    for x in range(7):
        v = x
        for name in seq:
            v = int(reg.call(ToolCall(name, {"x": v})).output)
        out.append(v)
    return tuple(out)


def test_tool_sequence_dialogue_asks_a_probe_then_solves():
    reg = build_unary_tool_registry()
    single = {_values(reg, (n,)) for n in TOOL_NAMES}
    by = {}
    for depth in (2, 3):
        for seq in product(TOOL_NAMES, repeat=depth):
            fn = _values(reg, seq)
            if fn not in single and fn not in by:
                by[fn] = seq
    rng = random.Random(61)
    u = UnifiedDialogueManager.from_default_checkpoints()
    for fn, seq in by.items():
        before = rng.sample(range(7), 3)
        q = rng.choice([x for x in range(7) if x not in before])
        turn = u.handle(make_sequence_prompt(before, [fn[x] for x in before], q))
        if turn.intent == "tool_sequence_ambiguous":
            x = u.toolseq.last_probe_state
            assert x is not None
            t2 = u.handle(f"{AFFINE_NAMES[x]}→{AFFINE_NAMES[fn[x]]}")
            assert t2.intent == "tool_sequence_solved"
            assert t2.answer == AFFINE_NAMES[fn[q]]
            assert u.active == "toolseq"
            kinds = {e.get("kind") for e in u.tool_events}
            assert "tool_sequence_probe_proposal" in kinds and "tool_sequence_solve" in kinds
            return
    raise AssertionError("no ambiguous tool-sequence target found")


def test_tool_sequence_dialogue_accepts_custom_catalog_and_depth():
    reg = build_unary_tool_registry()
    names = ("seq_add1", "seq_mul2")
    d = ToolSequenceDialogue(reg, names, max_depth=2)
    assert d.tool_names == names
    assert d.composer.max_depth == 2
    assert d.composer.registry is reg
