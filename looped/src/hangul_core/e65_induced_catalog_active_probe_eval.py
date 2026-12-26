"""E65: active probes on E64 invented-tool catalog ambiguities."""
from __future__ import annotations

import json
import random
from itertools import product
from pathlib import Path

from .affine_dialogue import AFFINE_NAMES
from .atomic_program_induction import AtomicProgramInducer
from .program_tool_promotion import ProgramToolPromoter
from .tool_sequence_composer import (
    TOOL_NAMES,
    ToolSequenceComposer,
    build_unary_tool_registry,
)
from .tool_sequence_dialogue import ToolSequenceDialogue, make_sequence_prompt
from .tools import ToolCall


def main() -> None:
    ind = AtomicProgramInducer(max_depth=3)
    base = build_unary_tool_registry()
    base_composer = ToolSequenceComposer(base, TOOL_NAMES, 3)

    def vals(seq, xs=range(7)):
        out = []
        for x in xs:
            v = x
            for name in seq:
                v = int(base.call(ToolCall(name, {"x": v})).output)
            out.append(v)
        return tuple(out)

    basefunc = {
        vals(seq) for d in (1, 2, 3) for seq in product(TOOL_NAMES, repeat=d)
    }
    chosen = []
    for h in ind.hypotheses:
        if len(h.program) == 3 and h.values not in basefunc:
            chosen.append(h)
        if len(chosen) == 3:
            break
    promoter = ProgramToolPromoter(base, ind.atoms)
    induced = [promoter.promote(h) for h in chosen]
    names = tuple(induced) + TOOL_NAMES
    targets = {}
    for seq in product(names, repeat=2):
        if not (set(seq) & set(induced)):
            continue
        fn = vals(seq)
        if fn not in basefunc:
            targets.setdefault(fn, seq)
    items = list(targets.items())
    rng = random.Random(64)
    rng.shuffle(items)
    items = items[:40]

    dlg = ToolSequenceDialogue(base, names, max_depth=2)
    initial_solved = initial_correct = after_solved = after_correct = 0
    abstain = 0
    probes = 0
    max_probes = 0
    ambiguous_states = []
    for fn, seq in items:
        before = rng.sample(range(7), 3)
        q = rng.choice([x for x in range(7) if x not in before])
        turn = dlg.handle(make_sequence_prompt(before, [fn[x] for x in before], q))
        if turn.intent == "tool_sequence_solved":
            initial_solved += 1
            initial_correct += int(turn.answer == AFFINE_NAMES[fn[q]])
        if turn.intent == "tool_sequence_ambiguous":
            ambiguous_states.append((fn, q, before, tuple(dlg.last_consistent_plans)))
            steps = 0
            while turn.intent == "tool_sequence_ambiguous" and steps < 6:
                x = dlg.last_probe_state
                steps += 1
                probes += 1
                turn = dlg.handle(f"{AFFINE_NAMES[x]}→{AFFINE_NAMES[fn[x]]}")
            max_probes = max(max_probes, steps)
        if turn.intent == "tool_sequence_solved":
            after_solved += 1
            after_correct += int(turn.answer == AFFINE_NAMES[fn[q]])
        else:
            abstain += 1
    # Policy baselines on the initially-ambiguous states (one probe budget).
    def pval(plan, x):
        return dlg._plan_value(plan, x)

    def answer_set(surv, q):
        return {pval(p, q) for p in surv}

    baseline = {}
    for policy in ("fixed", "random"):
        rr = random.Random(0) if policy == "random" else None
        one = 0
        for fn, q, before, surv0 in ambiguous_states:
            seen = set(before)
            opts = [x for x in range(7) if x not in seen and x != q]
            x = opts[0] if policy == "fixed" else rr.choice(opts)
            surv = [p for p in surv0 if pval(p, x) == fn[x]]
            one += int(len(answer_set(surv, q)) == 1)
        baseline[policy] = one
    out = {
        "experiment": "hangul_core_e65_induced_catalog_active_probe",
        "n": len(items),
        "initial_solved": initial_solved,
        "initial_correct": initial_correct,
        "initial_ambiguous": len(ambiguous_states),
        "after_active_solved": after_solved,
        "after_active_correct": after_correct,
        "after_active_abstain": abstain,
        "probes_total": probes,
        "max_probes_per_target": max_probes,
        "fixed_one_probe_success": baseline["fixed"],
        "random_one_probe_success": baseline["random"],
        "induced_rules": [list(h.program) for h in chosen],
    }
    # How many active one-probe successes among the initial ambiguities?
    # Re-run the first probe only for that particular statistic.
    active_one = 0
    for fn, q, before, surv0 in ambiguous_states:
        x = dlg._choose_probe(surv0, set(before), q)
        surv = [p for p in surv0 if pval(p, x) == fn[x]]
        active_one += int(len(answer_set(surv, q)) == 1)
    out["one_probe_after_initial_ambiguous"] = {
        "active": active_one, "fixed": baseline["fixed"], "random_seed0": baseline["random"],
    }
    path = Path("results/hangul_core/e65_induced_catalog_active_probe/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("WROTE", path)


if __name__ == "__main__":
    main()
