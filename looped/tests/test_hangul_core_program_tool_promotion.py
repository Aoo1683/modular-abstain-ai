from hangul_core.atomic_program_induction import (
    AtomicProgramInducer,
    build_program_hypotheses,
)
from hangul_core.program_tool_promotion import ProgramToolPromoter
from hangul_core.tools import ToolCall, ToolRegistry


def test_promoted_program_tool_works_and_can_be_demoted():
    ind = AtomicProgramInducer(max_depth=3)
    sq = next(h for h in ind.hypotheses if h.program == ("sq",))
    reg = ToolRegistry()
    promoter = ProgramToolPromoter(reg, ind.atoms)
    name = promoter.promote(sq)
    for x in range(7):
        r = promoter.call(name, x)
        assert r.ok and r.output == str(sq.values[x])
        assert r.details["program"] == ["sq"]
    assert promoter.demote(name) is True
    assert reg.call(ToolCall(name, {"x": 0})).ok is False


def test_promoted_rule_can_be_reused_as_an_atom_in_composition_search():
    ind = AtomicProgramInducer(max_depth=3)
    original = {h.values for h in ind.hypotheses}
    chosen = None
    for h in ind.hypotheses:
        g = tuple((h.values[x] + 3) % 7 for x in range(7))
        if g not in original:
            chosen = (h, g)
            break
    assert chosen is not None
    sq, g = chosen
    reg = ToolRegistry()
    promoter = ProgramToolPromoter(reg, ind.atoms)
    name = promoter.promote(sq)
    ext, _atoms = build_program_hypotheses(2, extra_atoms={name: sq.values})
    values_to_program = {v: p for v, p in ext}
    assert g in values_to_program
    assert name in values_to_program[g]
