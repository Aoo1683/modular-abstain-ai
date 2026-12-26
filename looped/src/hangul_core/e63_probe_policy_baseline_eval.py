"""E63: compare active/fixed/random distinguishing-probe policies on E61 ambiguities."""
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


def main() -> None:
    reg = build_unary_tool_registry()
    comp = ToolSequenceComposer(reg, TOOL_NAMES, 3)
    def vals(seq, xs=range(7)):
        out = []
        for x in xs:
            v = x
            for name in seq:
                v = comp._call(name, v)
            out.append(v)
        return tuple(out)
    single = {vals((n,)) for n in TOOL_NAMES}
    by = {}
    for depth in (2, 3):
        for seq in product(TOOL_NAMES, repeat=depth):
            fn = vals(seq)
            if fn not in single and fn not in by:
                by[fn] = seq
    rng = random.Random(61)
    amb = []
    for fn, seq in by.items():
        before = rng.sample(range(7), 3)
        q = rng.choice([x for x in range(7) if x not in before])
        r = comp.solve(before, [fn[x] for x in before], q, mode="memo")
        if r.answer is None:
            amb.append((fn, before, q, list(r.consistent_plans)))

    def qanswers(surv, q):
        return {vals(p, (q,))[0] for p in surv}

    def active_choice(surv, seen, q):
        best_x, best_score = None, None
        for x in range(7):
            if x in seen or x == q:
                continue
            buckets = {}
            for p in surv:
                buckets.setdefault(vals(p, (x,))[0], set()).add(vals(p, (q,))[0])
            score = sum(len(v) * len(v) for v in buckets.values())
            if best_score is None or score < best_score:
                best_x, best_score = x, score
        return best_x

    def run_policy(policy, seed=None, budget=4):
        rng2 = random.Random(seed) if seed is not None else None
        one = resolved = 0
        probes = 0
        for fn, before, q, surv0 in amb:
            surv = list(surv0)
            seen = set(before)
            steps = 0
            while len(qanswers(surv, q)) > 1 and steps < budget:
                opts = [x for x in range(7) if x not in seen and x != q]
                if not opts:
                    break
                if policy == "active":
                    x = active_choice(surv, seen, q)
                elif policy == "fixed":
                    x = opts[0]
                else:
                    x = rng2.choice(opts)
                seen.add(x)
                surv = [p for p in surv if vals(p, (x,))[0] == fn[x]]
                steps += 1
                if steps == 1 and len(qanswers(surv, q)) == 1:
                    one += 1
            if len(qanswers(surv, q)) == 1:
                resolved += 1
            probes += steps
        return {"one_probe_success": one, "budget4_success": resolved,
                "total_probes": probes}

    out = {
        "experiment": "hangul_core_e63_probe_policy_baseline",
        "ambiguous_n": len(amb),
        "active": run_policy("active"),
        "fixed": run_policy("fixed"),
    }
    runs = [run_policy("random", seed=s) for s in range(100)]
    out["random_100_seeds"] = {
        "one_probe_success_mean": sum(r["one_probe_success"] for r in runs) / 100,
        "one_probe_success_min": min(r["one_probe_success"] for r in runs),
        "one_probe_success_max": max(r["one_probe_success"] for r in runs),
        "budget4_success_mean": sum(r["budget4_success"] for r in runs) / 100,
        "total_probes_mean": sum(r["total_probes"] for r in runs) / 100,
        "total_probes_min": min(r["total_probes"] for r in runs),
        "total_probes_max": max(r["total_probes"] for r in runs),
    }
    path = Path("results/hangul_core/e63_probe_policy_baseline/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("WROTE", path)


if __name__ == "__main__":
    main()
