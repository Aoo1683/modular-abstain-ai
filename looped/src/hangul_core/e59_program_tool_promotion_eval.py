"""E59: promote unique atomic-program hypotheses into temporary tools and reuse them."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .atomic_program_induction import (
    AtomicProgramInducer,
    build_program_hypotheses,
)
from .program_tool_promotion import ProgramToolPromoter
from .tools import ToolCall, ToolRegistry


def main() -> None:
    ind = AtomicProgramInducer(max_depth=3)
    aff = {tuple((a * x + b) % 7 for x in range(7)) for a in range(7) for b in range(7)}
    non = [h for h in ind.hypotheses if h.values not in aff]
    rng = random.Random(58)
    targets = rng.sample(non, 700)
    unique = []
    for ti, target in enumerate(targets):
        sr = random.Random(1000 + ti)
        obs = sr.sample(range(7), 2)
        q = sr.choice([x for x in range(7) if x not in obs])
        res = ind.run(
            target.values, tuple(obs), tuple(target.values[x] for x in obs), q,
            max_queries=4, strategy="active",
        )
        if res["success"] and len(res["candidates"]) == 1:
            unique.append(res["candidates"][0])
    reg = ToolRegistry()
    promoter = ProgramToolPromoter(reg, ind.atoms)
    names = {}
    calls = correct = 0
    for i, h in enumerate(unique):
        name = promoter.promote(h)
        names[h.values] = name
        for x in range(7):
            r = reg.call(ToolCall(name, {"x": x}))
            calls += 1
            correct += int(r.ok and r.output == str(h.values[x]))
    out = {
        "experiment": "hangul_core_e59_program_tool_promotion",
        "unique_hypotheses": len(unique),
        "promoted": len(promoter.promoted),
        "promotion_validation_calls": calls,
        "promotion_validation_correct": correct,
    }
    print("promotion", out, flush=True)
    # Composition reuse: new target h(x)+3 (add3 after promoted rule).
    orig3 = {h.values for h in ind.hypotheses}
    raw4, _a4 = build_program_hypotheses(4)
    orig4 = {v for v, _p in raw4}
    hard = []
    for h in unique:
        g = tuple((h.values[x] + 3) % 7 for x in range(7))
        if g not in orig3:
            hard.append((h, g))
    reachable = used_promoted = in_orig4 = 0
    ext_sizes = []
    for h, g in hard:
        name = names[h.values]
        # Reuse via the registry handler itself (not just cached values).
        vals = []
        for x in range(7):
            r = reg.call(ToolCall(name, {"x": x}))
            if not r.ok:
                raise AssertionError(r.error)
            vals.append(int(r.output))
        ext, _atoms_ext = build_program_hypotheses(2, extra_atoms={name: tuple(vals)})
        ev = {v for v, _p in ext}
        ext_sizes.append(len(ev))
        if g in ev:
            reachable += 1
            prog = next(p for v, p in ext if v == g)
            used_promoted += int(name in prog)
        in_orig4 += int(g in orig4)
    out["composition_reuse"] = {
        "original_depth3_space": len(orig3),
        "original_depth4_space": len(orig4),
        "n_hard_composed_targets": len(hard),
        "promoted_atom_depth2_reachable": reachable,
        "reachable_programs_using_promoted": used_promoted,
        "original_depth4_membership": in_orig4,
        "extended_depth2_mean_space_size": sum(ext_sizes) / len(ext_sizes) if ext_sizes else None,
    }
    print("composition", out["composition_reuse"], flush=True)
    # Demotion is real: after removing a tool, calls fail cleanly.
    if names:
        some = next(iter(names.values()))
        ok_demote = promoter.demote(some)
        after = reg.call(ToolCall(some, {"x": 0}))
        out["demotion"] = {"demoted": ok_demote, "call_after_ok": after.ok}
    path = Path("results/hangul_core/e59_program_tool_promotion/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)


if __name__ == "__main__":
    main()
