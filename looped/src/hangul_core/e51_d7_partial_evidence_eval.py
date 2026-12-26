"""E51: D7 one-demo partial evidence with candidate answers and an active probe."""
from __future__ import annotations

import json
from pathlib import Path

from .dihedral_dialogue import D7_NAMES, DihedralConsensusDialogue, make_d7_prompt
from .dihedral_induction import build_dihedral_episodes, dihedral_split
from .unified_dialogue import UnifiedDialogueManager


def main() -> None:
    _tr, tef = dihedral_split(p=7, train_count=10)
    test = build_dihedral_episodes(tef, p=7)
    d = DihedralConsensusDialogue.from_wide_d7_checkpoints(threshold=2, fallback=True)
    paid = {"n": len(test), "immediate_solved": 0, "immediate_correct": 0,
            "ambiguous": 0, "probe_resolved": 0, "probe_correct": 0}
    for e in test:
        t = e.tokens
        x1, y1, query = int(t[0]), int(t[1]) - 7, int(t[-1]) - 14
        r = d.handle(make_d7_prompt((x1,), (y1,), query))
        if r.intent == "d7_verified_solved":
            paid["immediate_solved"] += 1
            paid["immediate_correct"] += int(r.answer == D7_NAMES[e.target])
            continue
        if r.intent != "d7_ambiguous" or d.pending is None:
            raise AssertionError((r.intent, r.reply))
        paid["ambiguous"] += 1
        p = d.pending
        probe = next(s for s in range(7) if s not in p.demo_before and s != query)
        a, b = e.permutation
        y_probe = (a * probe + b) % 7
        r2 = d.handle(f"{D7_NAMES[probe]}→{D7_NAMES[y_probe]}")
        paid["probe_resolved"] += int(r2.intent == "d7_verified_solved")
        paid["probe_correct"] += int(r2.intent == "d7_verified_solved" and r2.answer == D7_NAMES[e.target])
    out = {"experiment": "hangul_core_e51_d7_partial_evidence", "partial": paid}
    print("partial", paid)
    # Unified router check: one-demo ambiguous then probe follow-up stays in D7.
    u = UnifiedDialogueManager.from_default_checkpoints()
    e = next(e for e in test if e.query_state != int(e.tokens[0]))
    t = e.tokens
    prompt = make_d7_prompt((int(t[0]),), (int(t[1]) - 7,), int(t[-1]) - 14)
    r = u.handle(prompt)
    step1 = {"intent": r.intent, "active": u.active, "pending": u.d7.pending is not None}
    p = u.d7.pending
    probe = next(s for s in range(7) if s not in p.demo_before and s != p.query_state)
    a, b = e.permutation
    r2 = u.handle(f"{D7_NAMES[probe]}→{D7_NAMES[(a * probe + b) % 7]}")
    out["unified"] = {
        "first": step1,
        "second_intent": r2.intent,
        "second_active": u.active,
        "second_answer": r2.answer,
        "expected": D7_NAMES[e.target],
    }
    print("unified", out["unified"])
    path = Path("results/hangul_core/e51_d7_partial_evidence/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)


if __name__ == "__main__":
    main()
