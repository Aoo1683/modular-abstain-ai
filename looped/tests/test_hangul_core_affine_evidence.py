from hangul_core.affine_evidence import (
    affine_answer_candidates,
    affine_candidates,
    affine_probe_state,
)


def test_affine_one_demo_is_ambiguous_but_query_seen_is_known():
    a, b = 3, 2
    x1 = 1
    y1 = (a * x1 + b) % 7
    query = 2
    cands, answers = affine_answer_candidates((x1,), (y1,), query, 7)
    assert len(cands) == 7 and len(answers) == 7
    assert affine_answer_candidates((x1,), (y1,), x1, 7)[1] == (y1,)
    # Any unobserved non-query probe is fine; after it the affine pair is unique.
    u = affine_probe_state((x1,), query, 7)
    assert u is not None and u != query and u != x1
    y_u = (a * u + b) % 7
    cands2, answers2 = affine_answer_candidates((x1, u), (y1, y_u), query, 7)
    assert len(cands2) == 1 and answers2 == ((a * query + b) % 7,)
