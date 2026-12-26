"""E34: Korean dialogue with partial permutation evidence and repeated probes."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .korean_induction_dialogue import KoreanInductionDialogue
from .korean_permutation_induction import make_korean_prompt, state_names_for
from .permutation_evidence import analyze_partial_permutation
from .permutation_induction import (
    build_permutation_episodes,
    build_sampled_permutation_episodes,
    permutation_split,
)


def _episodes(n: int):
    if n == 5:
        _tr, te = permutation_split(n_states=5, train_count=96)
        return build_permutation_episodes(te, n_states=5)
    _tr, te = permutation_split(n_states=6, train_count=600)
    return build_sampled_permutation_episodes(te, n_states=6, orders_per_pair=1, seed=202)


def _prompt(n, demo_before, demo_after, query) -> str:
    names = state_names_for(n)
    return (
        f"상태 수: {n}\n"
        + make_korean_prompt(demo_before, demo_after, query, state_names=names)
    )


def main() -> None:
    rng = random.Random(34)
    out = {"experiment": "hangul_core_e34_partial_evidence_dialogue", "by_n": {}}
    for n in (5, 6):
        names = state_names_for(n)
        sample = rng.sample(_episodes(n), 300)
        one_step = {"ambiguous": 0, "resolved": 0, "correct": 0, "probes": []}
        multi_step = {"ambiguous": 0, "resolved": 0, "correct": 0, "probes": []}
        observed = {"decided": 0, "correct": 0}
        invalid_followup = {"pending_kept": 0, "resolved": 0}
        dialog = KoreanInductionDialogue.from_checkpoints()
        for idx, e in enumerate(sample):
            perm, q = e.permutation, e.query_state
            others = [s for s in range(n) if s != q]
            # n-2 demos → one probe should be needed.
            k = n - 2
            demo_in, demo_out = others[:k], [perm[s] for s in others[:k]]
            dialog.handle("초기화")
            t = dialog.handle(_prompt(n, demo_in, demo_out, q))
            if t.intent == "permutation_ambiguous" and dialog.pending_partial is not None:
                one_step["ambiguous"] += 1
                ctx = dialog.pending_partial
                st = analyze_partial_permutation(ctx.demo_before, ctx.demo_after, q, n)
                if st.probe_state is not None:
                    u = st.probe_state
                    t2 = dialog.handle(f"{names[u]}→{names[perm[u]]}")
                    one_step["probes"].append(1)
                    one_step["resolved"] += int(t2.intent == "permutation_solved")
                    one_step["correct"] += int(t2.answer == names[perm[q]])
            # n-3 demos → probe should be needed more than once.
            k = n - 3
            demo_in, demo_out = others[:k], [perm[s] for s in others[:k]]
            dialog.handle("초기화")
            t = dialog.handle(_prompt(n, demo_in, demo_out, q))
            steps = 0
            while dialog.pending_partial is not None:
                ctx = dialog.pending_partial
                st = analyze_partial_permutation(ctx.demo_before, ctx.demo_after, q, n)
                if st.probe_state is None:
                    break
                u = st.probe_state
                t = dialog.handle(f"{names[u]}→{names[perm[u]]}")
                steps += 1
                if steps > n:
                    break
            multi_step["probes"].append(steps)
            multi_step["ambiguous"] += int(steps > 0)
            multi_step["resolved"] += int(t.intent == "permutation_solved")
            multi_step["correct"] += int(t.answer == names[perm[q]])
            # Partial evidence with query already observed → immediate answer.
            k = n - 2
            demo_in = [q] + [s for s in range(n) if s != q][: k - 1]
            demo_out = [perm[s] for s in demo_in]
            dialog.handle("초기화")
            t = dialog.handle(_prompt(n, demo_in, demo_out, q))
            observed["decided"] += int(t.intent == "permutation_solved")
            observed["correct"] += int(t.answer == names[perm[q]])
            # A conflicting follow-up must be rejected without losing pending context.
            if idx < 50:
                k = n - 2
                demo_in, demo_out = others[:k], [perm[s] for s in others[:k]]
                dialog.handle("초기화")
                dialog.handle(_prompt(n, demo_in, demo_out, q))
                if dialog.pending_partial is not None:
                    ctx = dialog.pending_partial
                    st = analyze_partial_permutation(ctx.demo_before, ctx.demo_after, q, n)
                    u = st.probe_state
                    bad_out = demo_out[0]  # collides with an existing used output
                    t_bad = dialog.handle(f"{names[u]}→{names[bad_out]}")
                    kept = t_bad.intent == "permutation_inconsistent" and dialog.pending_partial is not None
                    t_ok = dialog.handle(f"{names[u]}→{names[perm[u]]}")
                    invalid_followup["pending_kept"] += int(kept)
                    invalid_followup["resolved"] += int(kept and t_ok.intent == "permutation_solved" and t_ok.answer == names[perm[q]])
        m = len(sample)
        out["by_n"][str(n)] = {
            "n": m,
            "one_probe": {
                "ambiguous_rate": one_step["ambiguous"] / m,
                "resolved_rate": one_step["resolved"] / m,
                "answer_correct_rate": one_step["correct"] / m,
                "mean_probes": sum(one_step["probes"]) / len(one_step["probes"]) if one_step["probes"] else None,
            },
            "repeated_probes": {
                "ambiguous_rate": multi_step["ambiguous"] / m,
                "resolved_rate": multi_step["resolved"] / m,
                "answer_correct_rate": multi_step["correct"] / m,
                "mean_probes": sum(multi_step["probes"]) / m,
                "max_probes": max(multi_step["probes"]),
            },
            "query_observed_partial": {
                "decided_rate": observed["decided"] / m,
                "answer_correct_rate": observed["correct"] / m,
            },
            "invalid_followup_50": {
                "pending_kept_rate": invalid_followup["pending_kept"] / 50,
                "resolved_after_recovery_rate": invalid_followup["resolved"] / 50,
            },
        }
        print(n, json.dumps(out["by_n"][str(n)], ensure_ascii=False, indent=2), flush=True)
    path = Path("results/hangul_core/e34_partial_evidence_dialogue/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)


if __name__ == "__main__":
    main()
