from hangul_core.permutation_evidence import (
    add_demo,
    analyze_partial_permutation,
    render_partial_status,
)


def test_partial_permutation_evidence_asks_a_probe_and_resolves():
    n = 6
    perm = (3, 0, 5, 2, 1, 4)  # arbitrary permutation
    q = 4
    demo_in = (0, 1, 2, 3)  # n-2 demos, excluding the query
    demo_out = tuple(perm[x] for x in demo_in)
    st = analyze_partial_permutation(demo_in, demo_out, q, n)
    assert st.status == "ambiguous" and len(st.candidate_answers) == 2
    assert st.probe_state is not None and st.probe_state != q and st.probe_state not in demo_in
    text = render_partial_status(st, ("빨강", "파랑", "노랑", "초록", "보라", "하양"))
    assert "하나로 정할 수 없습니다" in text and "예를 들어" in text
    before2, after2 = add_demo(demo_in, demo_out, st.probe_state, perm[st.probe_state])
    st2 = analyze_partial_permutation(before2, after2, q, n)
    assert st2.status == "decided" and st2.candidate_answers == (perm[q],)


def test_partial_evidence_query_seen_and_collision():
    n = 5
    perm = (2, 4, 0, 3, 1)
    # n-2 demos including the query: answer fixed even though full permutation is not.
    demo_in = (2, 0, 1)
    demo_out = tuple(perm[x] for x in demo_in)
    st = analyze_partial_permutation(demo_in, demo_out, 2, n)
    assert st.status == "decided" and st.candidate_answers == (perm[2],)
    # duplicate output for distinct inputs cannot be a permutation.
    bad = list(demo_out)
    bad[0] = bad[1]
    st_bad = analyze_partial_permutation(demo_in, bad, 2, n)
    assert st_bad.status == "inconsistent" and st_bad.candidate_answers == ()
