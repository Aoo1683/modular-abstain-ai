from hangul_core.self_questioning import BudgetedSelfQuestioningLoop, MethodOutcome


def _method(name, status, answers, calls=1):
    def run(before, after, query):
        return MethodOutcome(name, status, tuple(answers), calls=calls)
    return (name, run)


def test_self_questioning_keeps_budget_and_union_divergence_blocks_answer():
    methods = [
        _method("a", "ambiguous", (2, 3)),
        _method("b", "decided", (2,)),
        _method("c", "ambiguous", (4, 5)),
    ]
    loop = BudgetedSelfQuestioningLoop(methods, max_steps=2)
    r = loop.run((0, 1, 2), (0, 0, 0), 4)
    assert r.status == "needs_probe" and r.answer is None
    assert r.termination == "budget_exhausted"
    assert len(r.attempts) == 2 and r.answer_candidates == (2, 3)


def test_self_questioning_stops_on_duplicate_state_and_singleton_union():
    dup = [_method("a", "ambiguous", (2, 3)), _method("b", "ambiguous", (2, 3))]
    r = BudgetedSelfQuestioningLoop(dup, max_steps=3).run((0, 1), (0, 0), 2)
    assert r.status == "needs_probe" and r.termination == "duplicate_state"
    assert len(r.attempts) == 2
    one = [_method("a", "ambiguous", (2,))]
    r2 = BudgetedSelfQuestioningLoop(one, max_steps=3).run((0, 1), (0, 0), 2)
    assert r2.status == "solved" and r2.answer == 2
    assert r2.termination == "singleton_union"
