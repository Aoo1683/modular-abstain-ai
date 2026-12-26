"""E47: Korean affine rule-induction dialogue, active probe and unified routing."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .affine_dialogue import AFFINE_NAMES, AffineInductionDialogue, make_affine_prompt
from .affine_evidence import affine_probe_state
from .affine_induction import affine_split, build_affine_episodes
from .unified_dialogue import UnifiedDialogueManager


def main() -> None:
    _tr, tef = affine_split(p=7, train_count=37)
    test = build_affine_episodes(tef, p=7)
    d = AffineInductionDialogue()
    full_ok = 0
    for e in test:
        t = e.tokens
        before = (t[0], t[2])
        after = (t[1] - 7, t[3] - 7)
        query = t[-1] - 14
        r = d.handle(make_affine_prompt(before, after, query))
        full_ok += int(r.intent == "affine_solved" and r.answer == AFFINE_NAMES[e.target])
    sample = random.Random(47).sample(test, 1000)
    partial = {"n": len(sample), "immediate_solved": 0, "immediate_correct": 0,
               "ambiguous": 0, "probe_resolved": 0, "probe_correct": 0}
    for e in sample:
        t = e.tokens
        x1, y1, query = int(t[0]), int(t[1]) - 7, int(t[-1]) - 14
        d = AffineInductionDialogue()
        r = d.handle(make_affine_prompt((x1,), (y1,), query))
        if query == x1:
            partial["immediate_solved"] += int(r.intent == "affine_solved")
            partial["immediate_correct"] += int(r.intent == "affine_solved" and r.answer == AFFINE_NAMES[e.target])
            continue
        if r.intent == "affine_ambiguous" and d.pending is not None:
            partial["ambiguous"] += 1
            u = affine_probe_state((x1,), query, 7)
            a, b = e.permutation
            y_u = (a * u + b) % 7
            r2 = d.handle(f"{AFFINE_NAMES[u]}→{AFFINE_NAMES[y_u]}")
            partial["probe_resolved"] += int(r2.intent == "affine_solved")
            partial["probe_correct"] += int(r2.intent == "affine_solved" and r2.answer == AFFINE_NAMES[e.target])
    # Contradictory demos must abstain.
    bad = "일차 규칙을 예시로 알려줄게.\n상태 수: 7\n예시: 일→이, 일→삼\n질문: 삼 다음은?\n"
    r_bad = AffineInductionDialogue().handle(bad)
    out = {
        "experiment": "hangul_core_e47_affine_dialogue",
        "full_two_demo": {"n": len(test), "solved_correct": full_ok, "accuracy": full_ok / len(test)},
        "one_demo_partial": partial,
        "inconsistent_example": {"intent": r_bad.intent, "answer": r_bad.answer, "ok": r_bad.ok},
    }
    # Unified router integration.
    u = UnifiedDialogueManager.from_default_checkpoints()
    e = sample[0]
    t = e.tokens
    prompt = make_affine_prompt((t[0], t[2]), (t[1] - 7, t[3] - 7), t[-1] - 14)
    ut = u.handle(prompt)
    out["unified_router"] = {
        "intent": ut.intent, "active": u.active,
        "answer": ut.answer, "expected": AFFINE_NAMES[e.target],
    }
    ht = u.handle("도와줘")
    out["unified_help_has_affine"] = "일차함수 규칙 귀납" in ht.reply
    u.handle("초기화")
    out["reset_clears_affine"] = u.affine.last_answer is None and u.affine.pending is None
    print("full", out["full_two_demo"])
    print("partial", partial)
    print("inconsistent", out["inconsistent_example"])
    print("router", out["unified_router"], out["unified_help_has_affine"], out["reset_clears_affine"])
    path = Path("results/hangul_core/e47_affine_dialogue/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)


if __name__ == "__main__":
    main()
