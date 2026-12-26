"""E64: put invented program rules into the tool-sequence composition catalog."""
from __future__ import annotations

import json
import random
from itertools import product
from pathlib import Path

from .atomic_program_induction import AtomicProgramInducer
from .program_tool_promotion import ProgramToolPromoter
from .tool_sequence_composer import (
    TOOL_NAMES,
    ToolSequenceComposer,
    build_unary_tool_registry,
)
from .tools import ToolCall


def main() -> None:
    ind = AtomicProgramInducer(max_depth=3)
    base = build_unary_tool_registry()
    base_composer = ToolSequenceComposer(base, TOOL_NAMES, max_depth=3)
    def vals(seq, xs=range(7)):
        out = []
        for x in xs:
            v = x
            for name in seq:
                v = int(base.call(ToolCall(name, {"x": v})).output)
            out.append(v)
        return tuple(out)
    basefunc = {
        vals(seq) for depth in (1, 2, 3)
        for seq in product(TOOL_NAMES, repeat=depth)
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
    comp = ToolSequenceComposer(base, names, max_depth=2)
    base_succ = base_wrong = base_abstain = 0
    with_succ = wrong = abstain = 0
    calls = 0
    for fn, seq in items:
        xs = rng.sample(range(7), 3)
        q = rng.choice([x for x in range(7) if x not in xs])
        after = [fn[x] for x in xs]
        rb = base_composer.solve(xs, after, q, mode="memo")
        if rb.answer is None:
            base_abstain += 1
        elif rb.answer == fn[q]:
            base_succ += 1
        else:
            base_wrong += 1
        r = comp.solve(xs, after, q, mode="memo")
        calls += r.calls
        if r.answer is None:
            abstain += 1
        elif r.answer == fn[q]:
            with_succ += 1
        else:
            wrong += 1
    out = {
        "experiment": "hangul_core_e64_induced_tools_in_composition",
        "base_tool_names": list(TOOL_NAMES),
        "induced_rules": [
            {"name": name, "program": list(h.program), "values": list(h.values)}
            for name, h in zip(induced, chosen)
        ],
        "base_depth3_functions": len(basefunc),
        "target_functions_total": len(targets),
        "evaluated_targets": len(items),
        "baseline_without_induced_depth3": base_succ,
        "baseline_wrong": base_wrong,
        "baseline_abstain": base_abstain,
        "with_induced_depth2_success": with_succ,
        "wrong": wrong,
        "abstain": abstain,
        "mean_calls_with_induced": calls / len(items),
    }
    path = Path("results/hangul_core/e64_induced_tools_in_composition/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("WROTE", path)


if __name__ == "__main__":
    main()
