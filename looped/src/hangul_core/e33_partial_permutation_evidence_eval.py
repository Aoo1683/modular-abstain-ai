"""E33: partial permutation evidence, candidate answers, and active probe."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .korean_permutation_induction import state_names_for
from .permutation_evidence import (
    add_demo,
    analyze_partial_permutation,
    render_partial_status,
)
from .permutation_induction import (
    build_permutation_episodes,
    build_sampled_permutation_episodes,
    permutation_split,
)


def _heldout(n: int):
    if n == 5:
        _tr, te = permutation_split(n_states=5, train_count=96)
        return build_permutation_episodes(te, n_states=5)
    _tr, te = permutation_split(n_states=6, train_count=600)
    return build_sampled_permutation_episodes(te, n_states=6, orders_per_pair=1, seed=202)


def main() -> None:
    rng = random.Random(33)
    out = {"experiment": "hangul_core_e33_partial_permutation_evidence", "by_n": {}}
    for n in (5, 6):
        names = state_names_for(n)
        sample = rng.sample(_heldout(n), 2000)
        initial_ambiguous = 0
        initial_candidate_sizes = []
        resolved = 0
        probes_needed = []
        seen_query_decided = 0
        seen_query_correct = 0
        collision_inconsistent = 0
        sample_conversation = None
        for i, e in enumerate(sample):
            perm = e.permutation
            q = e.query_state
            # n-2 demos, deliberately excluding the query state.
            others = [s for s in range(n) if s != q]
            demo_in = others[: n - 2]
            demo_out = [perm[x] for x in demo_in]
            st = analyze_partial_permutation(demo_in, demo_out, q, n)
            initial_candidate_sizes.append(len(st.candidate_answers))
            initial_ambiguous += int(st.status == "ambiguous")
            steps = 0
            cur_in, cur_out, cur = list(demo_in), list(demo_out), st
            while cur.status == "ambiguous":
                assert cur.probe_state is not None
                u = cur.probe_state
                cur_in, cur_out = add_demo(cur_in, cur_out, u, perm[u])
                cur = analyze_partial_permutation(cur_in, cur_out, q, n)
                steps += 1
                if steps > n:
                    raise AssertionError("probe did not resolve after n steps")
            probes_needed.append(steps)
            resolved += int(cur.status == "decided" and cur.candidate_answers == (int(perm[q]),))
            if i == 0:
                sample_conversation = {
                    "prompt_example": f"n={n}, query={names[q]}, demos="
                                      + ", ".join(f"{names[b]}→{names[a]}" for b, a in zip(demo_in, demo_out)),
                    "ambiguous_reply": render_partial_status(st, names),
                    "probe_state": names[st.probe_state] if st.probe_state is not None else None,
                    "after_probe_reply": render_partial_status(cur, names),
                    "gold_answer": names[perm[q]],
                }
            # Same number of demos but query is among the observed inputs:
            # the query answer is already fixed even though the full permutation is not.
            observed_in = [q] + [x for x in range(n) if x != q][: n - 3]
            observed_out = [perm[x] for x in observed_in]
            st_obs = analyze_partial_permutation(observed_in, observed_out, q, n)
            seen_query_decided += int(st_obs.status == "decided")
            seen_query_correct += int(st_obs.status == "decided" and st_obs.candidate_answers == (int(perm[q]),))
            # Output collision must be classified inconsistent.
            if len(demo_out) >= 2:
                bad_out = list(demo_out)
                bad_out[0] = bad_out[1]
                st_bad = analyze_partial_permutation(demo_in, bad_out, q, n)
                collision_inconsistent += int(st_bad.status == "inconsistent")
        m = len(sample)
        out["by_n"][str(n)] = {
            "n": m,
            "initial_status_ambiguous": initial_ambiguous / m,
            "mean_initial_candidate_answers": sum(initial_candidate_sizes) / m,
            "resolved_after_probes_accuracy": resolved / m,
            "mean_probes_needed": sum(probes_needed) / m,
            "query_observed_partial_decided_rate": seen_query_decided / m,
            "query_observed_partial_accuracy": seen_query_correct / m,
            "collision_inconsistent_rate": collision_inconsistent / m,
            "sample_conversation": sample_conversation,
        }
        print(n, json.dumps(out["by_n"][str(n)], ensure_ascii=False, indent=2), flush=True)
    path = Path("results/hangul_core/e33_partial_permutation_evidence/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)


if __name__ == "__main__":
    main()
