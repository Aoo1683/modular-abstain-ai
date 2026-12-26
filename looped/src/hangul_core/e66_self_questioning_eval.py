"""E66: budgeted self-questioning loop vs immediate-question baseline."""
from __future__ import annotations

import json
import random
from collections import Counter
from itertools import product
from pathlib import Path

from .affine_dialogue import AFFINE_NAMES
from .atomic_program_induction import AtomicProgramInducer
from .program_tool_promotion import ProgramToolPromoter
from .self_questioning import BudgetedSelfQuestioningLoop, MethodOutcome
from .tool_sequence_composer import (
    TOOL_NAMES,
    ToolSequenceComposer,
    build_unary_tool_registry,
)
from .tool_sequence_dialogue import ToolSequenceDialogue
from .tools import ToolCall


def main() -> None:
    ind = AtomicProgramInducer(max_depth=3)
    base_reg = build_unary_tool_registry()
    base_comp = ToolSequenceComposer(base_reg, TOOL_NAMES, 3)

    def vals(seq):
        out = []
        for x in range(7):
            v = x
            for name in seq:
                v = int(base_reg.call(ToolCall(name, {"x": v})).output)
            out.append(v)
        return tuple(out)

    basefunc = {
        vals(seq) for d in (1, 2, 3) for seq in product(TOOL_NAMES, repeat=d)
    }
    single = {vals((n,)) for n in TOOL_NAMES}
    by = {}
    for depth in (2, 3):
        for seq in product(TOOL_NAMES, repeat=depth):
            fn = vals(seq)
            if fn not in single and fn not in by:
                by[fn] = seq
    rng = random.Random(61)
    ambiguous = []
    for fn, seq in by.items():
        before = rng.sample(range(7), 3)
        q = rng.choice([x for x in range(7) if x not in before])
        after = [fn[x] for x in before]
        r = base_comp.solve(before, after, q, mode="memo")
        if r.answer is None:
            ambiguous.append((fn, before, after, q, r))

    # Build the E64 expanded catalog for method 3.
    chosen = []
    for h in ind.hypotheses:
        if len(h.program) == 3 and h.values not in basefunc:
            chosen.append(h)
        if len(chosen) == 3:
            break
    promoter = ProgramToolPromoter(base_reg, ind.atoms)
    induced = [promoter.promote(h) for h in chosen]
    expanded_comp = ToolSequenceComposer(
        base_reg, tuple(TOOL_NAMES) + tuple(induced), 2
    )

    def outcome_from_toolseq(name, r):
        if not r.consistent_plans:
            status = "inconsistent"
        elif r.answer is not None:
            status = "decided"
        else:
            status = "ambiguous"
        return MethodOutcome(name, status, tuple(r.answer_candidates), r.calls)

    def base_method(before, after, q):
        return outcome_from_toolseq(
            "base_tool_sequence",
            base_comp.solve(before, after, q, mode="memo"),
        )

    def atomic_method(before, after, q):
        cands = ind.consistent(before, after)
        answers = tuple(sorted({h.values[q] for h in cands}))
        if not cands:
            status = "inconsistent"
        elif len(answers) == 1:
            status = "decided"
        else:
            status = "ambiguous"
        return MethodOutcome(
            "atomic_program", status, answers, calls=len(ind.hypotheses),
        )

    def expanded_method(before, after, q):
        return outcome_from_toolseq(
            "promoted_catalog_tool_sequence",
            expanded_comp.solve(before, after, q, mode="memo"),
        )

    loop = BudgetedSelfQuestioningLoop(
        [("base", base_method), ("atomic", atomic_method), ("expanded", expanded_method)],
        max_steps=3,
    )
    dialogue = ToolSequenceDialogue(base_reg, TOOL_NAMES, 3)

    status_counts = Counter()
    termination_counts = Counter()
    steps = []
    union_sizes = []
    user_questions = 0
    baseline_success = 0
    baseline_questions = 0
    wrong_if_trusted = {}
    loops_solved_wrong = 0
    all_results = []
    for fn, before, after, q, base_res in ambiguous:
        result = loop.run(before, after, q)
        all_results.append(result)
        status_counts[result.status] += 1
        termination_counts[result.termination] += 1
        steps.append(len(result.attempts))
        union_sizes.append(len(result.answer_candidates))
        if result.status == "solved" and result.answer != fn[q]:
            loops_solved_wrong += 1
        if result.status == "needs_probe":
            user_questions += 1
        # Track how dangerous a naive "first unique method answer" would be.
        for out in result.attempts:
            if out.status == "decided":
                rec = wrong_if_trusted.setdefault(out.method, {"correct": 0, "wrong": 0})
                rec["correct" if out.answer_candidates[0] == fn[q] else "wrong"] += 1
        # Immediate-question baseline: use the base active probe, then verify.
        probe = dialogue._choose_probe(base_res.consistent_plans, set(before), q)
        baseline_questions += 1
        r2 = base_comp.solve(
            before + [probe], after + [fn[probe]], q, mode="memo"
        )
        baseline_success += int(r2.answer == fn[q])

    out = {
        "experiment": "hangul_core_e66_self_questioning",
        "n": len(ambiguous),
        "self_question_loop": {
            "status_counts": dict(status_counts),
            "termination_counts": dict(termination_counts),
            "mean_steps": sum(steps) / len(steps),
            "mean_union_size": sum(union_sizes) / len(union_sizes),
            "solved_before_user_question": status_counts.get("solved", 0),
            "user_questions_required": user_questions,
            "wrong_answers_if_loop_accepts": loops_solved_wrong,
            "naive_unique_method_answer_audit": wrong_if_trusted,
        },
        "immediate_question_baseline": {
            "user_questions": baseline_questions,
            "success_after_one_probe": baseline_success,
            "n": len(ambiguous),
        },
        "criterion": (
            "self-questioning is rejected as a question-reduction method if "
            "solved_before_user_question=0 and user_questions_required equals baseline."
        ),
    }
    by_method = {}
    for result in all_results:
        for attempt in result.attempts:
            rec = by_method.setdefault(attempt.method, {"attempts": 0, "call_units": 0})
            rec["attempts"] += 1
            rec["call_units"] += attempt.calls
    out["cost_by_method"] = by_method
    out["baseline_initial_tool_call_units"] = sum(r.calls for *_, r in ambiguous)
    out["self_questioning_extra_method_attempts"] = 2 * len(ambiguous)
    path = Path("results/hangul_core/e66_self_questioning/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("WROTE", path)


if __name__ == "__main__":
    main()
