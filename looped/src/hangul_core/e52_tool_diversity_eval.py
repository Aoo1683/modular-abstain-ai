"""E52: multiple candidate-search tools and deterministic tool selection."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .affine_induction import affine_split, build_affine_episodes
from .dihedral_induction import build_dihedral_episodes, dihedral_split
from .dialogue import LimitedDialogueManager
from .permutation_induction import (
    build_permutation_episodes,
    permutation_split,
)
from .tools import ToolSelector, build_default_registry


def main() -> None:
    main_manager = LimitedDialogueManager.from_default_checkpoints()
    reg = build_default_registry(main_manager.systems)
    out = {"experiment": "hangul_core_e52_tool_diversity", "tool_names": reg.names()}
    # Selection policy.
    c1 = ToolSelector.select("main_verification_failed", task="bracket_depth", prompt="x")
    c2 = ToolSelector.select("affine_partial", demo_before=[1], demo_after=[2], query=3)
    c3 = ToolSelector.select("dihedral_partial", demo_before=[1], demo_after=[2], query=3)
    c4 = ToolSelector.select("permutation_partial", n_states=5, demo_before=[0], demo_after=[1], query=2)
    out["selection"] = [c.name for c in (c1, c2, c3, c4)]
    # Affine one-demo candidate-search tool.
    _tr, te = affine_split(p=7, train_count=37)
    affine_eps = build_affine_episodes(te, p=7)
    a_sample = random.Random(52).sample(affine_eps, 200)
    a_initial = {}
    a_ok = 0
    for e in a_sample:
        t = e.tokens
        x, y, q = int(t[0]), int(t[1]) - 7, int(t[-1]) - 14
        r = reg.call(ToolSelector.select("affine_partial", demo_before=[x], demo_after=[y], query=q))
        status = r.details.get("status")
        a_initial[status] = a_initial.get(status, 0) + 1
        if status == "decided":
            a_ok += int(r.output == str(e.target))
        elif status == "ambiguous":
            probe = r.details["probe_state"]
            a, b = e.permutation
            r2 = reg.call(ToolSelector.select(
                "affine_partial", demo_before=[x, probe], demo_after=[y, (a * probe + b) % 7], query=q
            ))
            a_ok += int(r2.details.get("status") == "decided" and r2.output == str(e.target))
    out["affine_tool"] = {"n": len(a_sample), "initial_status_counts": a_initial, "resolved_correct": a_ok}
    # D7 one-demo candidate-search tool.
    _tr, tef = dihedral_split(p=7, train_count=10)
    d7_eps = build_dihedral_episodes(tef, p=7)
    d_sample = random.Random(52).sample(d7_eps, 200)
    d_initial = {}
    d_ok = 0
    for e in d_sample:
        t = e.tokens
        x, y, q = int(t[0]), int(t[1]) - 7, int(t[-1]) - 14
        r = reg.call(ToolSelector.select("dihedral_partial", demo_before=[x], demo_after=[y], query=q))
        status = r.details.get("status")
        d_initial[status] = d_initial.get(status, 0) + 1
        if status == "decided":
            d_ok += int(r.output == str(e.target))
        elif status == "ambiguous":
            probe = r.details["probe_state"]
            a, b = e.permutation
            r2 = reg.call(ToolSelector.select(
                "dihedral_partial", demo_before=[x, probe], demo_after=[y, (a * probe + b) % 7], query=q
            ))
            d_ok += int(r2.details.get("status") == "decided" and r2.output == str(e.target))
    out["dihedral_tool"] = {"n": len(d_sample), "initial_status_counts": d_initial, "resolved_correct": d_ok}
    # Permutation partial-evidence tool (n=5, n-2 demos, query excluded).
    _tr, te5 = permutation_split(n_states=5, train_count=96)
    eps5 = build_permutation_episodes(te5, n_states=5)
    p_sample = random.Random(52).sample(eps5, 200)
    p_status = {}
    p_ok = 0
    for e in p_sample:
        q = e.query_state
        others = [s for s in range(5) if s != q][:3]
        before = others
        after = [e.permutation[s] for s in before]
        r = reg.call(ToolSelector.select(
            "permutation_partial", n_states=5, demo_before=before, demo_after=after, query=q
        ))
        status = r.details["status"]
        p_status[status] = p_status.get(status, 0) + 1
        if status == "ambiguous":
            probe = r.details["probe_state"]
            r2 = reg.call(ToolSelector.select(
                "permutation_partial", n_states=5,
                demo_before=before + [probe], demo_after=after + [e.permutation[probe]],
                query=q,
            ))
            p_ok += int(r2.details["status"] == "decided" and r2.details["answer_candidates"] == [e.target])
    out["permutation_tool"] = {"n": len(p_sample), "initial_status_counts": p_status, "resolved_correct": p_ok}
    path = Path("results/hangul_core/e52_tool_diversity/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
