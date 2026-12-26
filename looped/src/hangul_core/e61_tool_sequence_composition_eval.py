"""E61: autonomous short tool-sequence composition, verification and call cost."""
from __future__ import annotations

import json
import random
from itertools import product
from pathlib import Path

from .tool_sequence_composer import (
    TOOL_NAMES,
    ToolSequenceComposer,
    build_unary_tool_registry,
)


def _compose_values(registry, sequence, xs=range(7)):
    from .tools import ToolCall
    out = []
    for x in xs:
        v = int(x)
        for name in sequence:
            v = int(registry.call(ToolCall(name, {"x": v})).output)
        out.append(v)
    return tuple(out)


def main() -> None:
    registry = build_unary_tool_registry()
    # Target functions are compositions of at least two tools, not a single tool.
    single_funcs = {_compose_values(registry, (n,)) for n in TOOL_NAMES}
    by_function = {}
    for depth in (2, 3):
        for seq in product(TOOL_NAMES, repeat=depth):
            fn = _compose_values(registry, seq)
            if fn not in single_funcs and fn not in by_function:
                by_function[fn] = seq
    targets = list(by_function.items())
    print("targets", len(targets), "single_funcs", len(single_funcs))
    out = {
        "experiment": "hangul_core_e61_tool_sequence_composition",
        "n_targets": len(targets),
        "tool_names": list(TOOL_NAMES),
        "by_mode": {},
    }

    def evaluate(mode: str, max_depth: int):
        rng = random.Random(61)
        comp = ToolSequenceComposer(registry, TOOL_NAMES, max_depth=max_depth)
        success = wrong = abstain = 0
        calls = 0
        zero_call_trials = 0
        for fn, seq in targets:
            before = rng.sample(range(7), 3)
            q = rng.choice([x for x in range(7) if x not in before])
            after = [fn[x] for x in before]
            r = comp.solve(before, after, q, mode=mode)
            calls += r.calls
            if r.answer is None:
                abstain += 1
            elif r.answer == fn[q]:
                success += 1
            else:
                wrong += 1
        return {
            "n": len(targets), "success": success, "wrong": wrong,
            "abstain": abstain, "success_rate": success / len(targets),
            "mean_calls": calls / len(targets), "total_calls": calls,
        }

    for name, mode, depth in (
        ("single_tool_depth1", "memo", 1),
        ("naive_depth3", "naive", 3),
        ("prefix_cache_depth3", "prefix", 3),
        ("memo_cache_depth3", "memo", 3),
    ):
        res = evaluate(mode, depth)
        out["by_mode"][name] = res
        print(name, res, flush=True)

    # Same survivor answers? Compare the two depth-3 modes on a small audit.
    rng = random.Random(61)
    comp = ToolSequenceComposer(registry, TOOL_NAMES, max_depth=3)
    equal = 0
    for fn, seq in targets[:30]:
        before = rng.sample(range(7), 3)
        q = rng.choice([x for x in range(7) if x not in before])
        after = [fn[x] for x in before]
        r1 = comp.solve(before, after, q, mode="naive")
        r2 = comp.solve(before, after, q, mode="memo")
        equal += int(r1.answer == r2.answer and r1.answer_candidates == r2.answer_candidates)
    out["answer_equivalence_audit_30"] = equal
    path = Path("results/hangul_core/e61_tool_sequence_composition/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)


if __name__ == "__main__":
    main()
