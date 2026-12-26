"""E67: mixed-family follow-up — atomic-program targets under self-questioning."""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from .atomic_program_induction import AtomicProgramInducer
from .tool_sequence_composer import (
    TOOL_NAMES,
    ToolSequenceComposer,
    build_unary_tool_registry,
)
from .tool_sequence_dialogue import ToolSequenceDialogue


def main() -> None:
    ind = AtomicProgramInducer(3)
    reg = build_unary_tool_registry()
    comp = ToolSequenceComposer(reg, TOOL_NAMES, 3)
    dlg = ToolSequenceDialogue(reg, TOOL_NAMES, 3)
    affine = {tuple((a * x + b) % 7 for x in range(7)) for a in range(7) for b in range(7)}
    non = [h for h in ind.hypotheses if h.values not in affine]
    rng = random.Random(67)
    st = Counter()
    for t in rng.sample(non, 200):
        before = rng.sample(range(7), 3)
        q = rng.choice([x for x in range(7) if x not in before])
        after = [t.values[x] for x in before]
        r = comp.solve(before, after, q, mode="memo")
        if r.answer is not None:
            st["single_decided"] += 1
            st["single_correct"] += int(r.answer == t.values[q])
            st["single_wrong"] += int(r.answer != t.values[q])
        elif r.consistent_plans:
            st["single_ambiguous"] += 1
            x = dlg._choose_probe(r.consistent_plans, set(before), q)
            r2 = comp.solve(before + [x], after + [t.values[x]], q, mode="memo")
            st["after_probe_attempt"] += 1
            st["after_probe_solved"] += int(r2.answer is not None)
            st["after_probe_correct"] += int(r2.answer == t.values[q])
            st["after_probe_wrong"] += int(r2.answer is not None and r2.answer != t.values[q])
        else:
            st["single_inconsistent"] += 1
        cands = ind.consistent(before, after)
        atomic_answers = {h.values[q] for h in cands}
        possible = set(r.answer_candidates) | atomic_answers
        if len(possible) == 1:
            st["union_solved"] += 1
            st["union_correct"] += int(next(iter(possible)) == t.values[q])
        else:
            st["union_needs_probe"] += 1
    out = {
        "experiment": "hangul_core_e67_mixed_family_self_questioning",
        "n": 200,
        "baseline_single_sequence_immediate_question": {
            "single_decided": st["single_decided"],
            "single_correct": st["single_correct"],
            "single_wrong": st["single_wrong"],
            "single_ambiguous": st["single_ambiguous"],
            "single_inconsistent": st["single_inconsistent"],
            "user_questions": st["single_ambiguous"],
            "after_probe_attempted": st["after_probe_attempt"],
            "after_probe_solved": st["after_probe_solved"],
            "after_probe_correct": st["after_probe_correct"],
            "after_probe_wrong": st["after_probe_wrong"],
            "total_correct": st["single_correct"] + st["after_probe_correct"],
            "total_wrong": st["single_wrong"] + st["after_probe_wrong"],
        },
        "self_questioning_union_base_atomic": {
            "solved_before_user_question": st["union_solved"],
            "correct": st["union_correct"],
            "needs_probe": st["union_needs_probe"],
            "wrong": 0,
        },
        "note": (
            "Atomic-program targets. Baseline uses tool-sequence only and asks one "
            "probe when ambiguous, abstains when inconsistent. Union self-questioning "
            "solves only7/200 before a question and leaves193 needing probe; not a "
            "question-reduction win. It does block50 base wrong answers by union."
        ),
    }
    path = Path("results/hangul_core/e67_mixed_family_self_questioning/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("WROTE", path)


if __name__ == "__main__":
    main()
