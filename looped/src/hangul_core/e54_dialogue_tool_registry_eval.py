"""E54: verify affine/D7 dialogue candidate searches go through ToolRegistry."""
from __future__ import annotations

import json
from pathlib import Path

from .affine_dialogue import make_affine_prompt
from .affine_induction import affine_split, build_affine_episodes
from .dihedral_dialogue import D7_NAMES, make_d7_prompt
from .dihedral_induction import build_dihedral_episodes, dihedral_split
from .unified_dialogue import UnifiedDialogueManager


def main() -> None:
    u = UnifiedDialogueManager.from_default_checkpoints()
    # Affine full prompt through unified.
    _tr, te = affine_split(p=7, train_count=37)
    ae = build_affine_episodes(te, p=7)[0]
    t = ae.tokens
    prompt_a = make_affine_prompt((t[0], t[2]), (t[1] - 7, t[3] - 7), t[-1] - 14)
    ta = u.handle(prompt_a)
    a_events = list(u.affine.tool_events)
    affine_unified_last = u.last_tool_call.to_dict() if u.last_tool_call else None
    # D7 full prompt through unified.
    _tr, tef = dihedral_split(p=7, train_count=10)
    de = build_dihedral_episodes(tef, p=7)[0]
    t = de.tokens
    prompt_d = make_d7_prompt((t[0], t[2]), (t[1] - 7, t[3] - 7), t[-1] - 14)
    td = u.handle(prompt_d)
    d_events = list(u.d7.tool_events)
    out = {
        "experiment": "hangul_core_e54_dialogue_tool_registry",
        "affine": {
            "intent": ta.intent, "answer": ta.answer,
            "tool_event_count": len(a_events),
            "last_call": a_events[-1]["call"] if a_events else None,
            "unified_last_call": affine_unified_last,
        },
        "d7": {
            "intent": td.intent, "answer": td.answer,
            "tool_event_count": len(d_events),
            "last_call": d_events[-1]["call"] if d_events else None,
        },
        "unified_tool_events_total": len(u.tool_events),
    }
    assert a_events and a_events[-1]["call"]["name"] == "affine_candidate_search"
    assert d_events and d_events[-1]["call"]["name"] == "dihedral_candidate_search"
    assert out["affine"]["answer"] is not None and out["d7"]["answer"] is not None
    path = Path("results/hangul_core/e54_dialogue_tool_registry/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("WROTE", path)


if __name__ == "__main__":
    main()
