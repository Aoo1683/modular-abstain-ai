from hangul_core.atomic_program_induction import (
    AtomicProgramInducer,
    execute_program,
)


def test_atomic_program_space_contains_affine_and_non_affine_functions():
    ind = AtomicProgramInducer(max_depth=3)
    assert len(ind.atoms) == 21
    assert len(ind.hypotheses) == 1900
    affine = {
        tuple((a * x + b) % 7 for x in range(7))
        for a in range(7) for b in range(7)
    }
    assert sum(h.values in affine for h in ind.hypotheses) == 49
    for h in ind.hypotheses[:100]:
        assert tuple(execute_program(h.program, x, ind.atoms) for x in range(7)) == h.values


def test_active_falsification_query_is_discriminating_and_budgeted():
    ind = AtomicProgramInducer(max_depth=3)
    # square target with initial demos 0->0, 1->1, target query 3
    t = next(h for h in ind.hypotheses if h.program == ("sq",))
    before, after = [0, 1], [t.values[0], t.values[1]]
    cands = ind.consistent(before, after)
    assert len(cands) > 1
    q = ind.choose_query(cands, before, 3, strategy="active")
    assert q not in before and q != 3
    assert len({h.values[q] for h in cands}) > 1
    res = ind.run(t.values, before, after, 3, max_queries=2, strategy="active")
    assert res["queries"] <= 2
    # Only answer when every survivor agrees on the target query.
    if res["success"]:
        assert len(res["answers"]) == 1 and res["answers"][0] == t.values[3]


def test_observation_cannot_separate_hypotheses_that_differ_only_at_query():
    ind = AtomicProgramInducer(max_depth=3)
    identity = tuple(range(7))
    res = ind.run(identity, [0, 1], [0, 1], 2, max_queries=6, strategy="active")
    assert res["success"] is False
    assert res["queries"] == 4  # all non-query states were observed
    assert len(res["candidates"]) == 7
    assert len(res["answers"]) == 7  # every answer remains possible → abstain
