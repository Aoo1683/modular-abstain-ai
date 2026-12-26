from hangul_core.tool_sequence_composer import (
    ToolSequenceComposer,
    build_unary_tool_registry,
)
from hangul_core.tools import ToolCall


def _values(reg, sequence, xs=range(7)):
    out = []
    for x in xs:
        v = x
        for name in sequence:
            v = int(reg.call(ToolCall(name, {"x": v})).output)
        out.append(v)
    return tuple(out)


def test_tool_sequence_composer_finds_composed_rule_and_subtracts_to_single():
    reg = build_unary_tool_registry()
    target = ("seq_add1", "seq_mul2")
    fn = _values(reg, target)
    before, q = [0, 1, 2], 4
    after = [fn[x] for x in before]
    comp = ToolSequenceComposer(reg, max_depth=3)
    r = comp.solve(before, after, q, mode="memo")
    assert r.answer == fn[q] and r.answer is not None
    assert target in r.consistent_plans
    single = ToolSequenceComposer(reg, max_depth=1).solve(before, after, q, mode="memo")
    assert single.answer is None


def test_sequence_composer_caches_reduce_calls_with_same_answers():
    reg = build_unary_tool_registry()
    fn = _values(reg, ("seq_sq", "seq_add4", "seq_mul2"))
    before, q = [0, 1, 2], 5
    after = [fn[x] for x in before]
    comp = ToolSequenceComposer(reg, max_depth=3)
    naive = comp.solve(before, after, q, mode="naive")
    prefix = comp.solve(before, after, q, mode="prefix")
    memo = comp.solve(before, after, q, mode="memo")
    assert naive.answer == prefix.answer == memo.answer
    assert naive.answer_candidates == memo.answer_candidates
    assert memo.calls <= prefix.calls <= naive.calls
    assert memo.calls < naive.calls
