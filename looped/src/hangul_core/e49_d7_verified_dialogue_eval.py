"""E49: D7 dialogue escalation from seed consensus to exact candidate verification."""
from __future__ import annotations

import json
from pathlib import Path

from .dihedral_dialogue import (
    D7_NAMES,
    DihedralConsensusDialogue,
    make_d7_prompt,
)
from .dihedral_induction import build_dihedral_episodes, dihedral_split
from .unified_dialogue import UnifiedDialogueManager


def _prompt_target(e):
    t = e.tokens
    before = (int(t[0]), int(t[2]))
    after = (int(t[1]) - 7, int(t[3]) - 7)
    query = int(t[-1]) - 14
    return make_d7_prompt(before, after, query), D7_NAMES[e.target]


def main() -> None:
    _tr, tef = dihedral_split(p=7, train_count=10)
    test = build_dihedral_episodes(tef, p=7)
    d = DihedralConsensusDialogue.from_wide_d7_checkpoints(threshold=2, fallback=True)
    counts = {}
    correct = 0
    samples = {}
    for e in test:
        prompt, target = _prompt_target(e)
        t = d.handle(prompt)
        counts[t.intent] = counts.get(t.intent, 0) + 1
        correct += int(t.answer == target)
        if t.intent not in samples:
            samples[t.intent] = {"prompt": prompt, "reply": t.reply, "gold": target, "answer": t.answer}
    out = {
        "experiment": "hangul_core_e49_d7_verified_dialogue",
        "n": len(test),
        "intent_counts": counts,
        "answer_coverage": sum(counts.get(k, 0) for k in ("d7_consensus_solved", "d7_verified_solved")) / len(test),
        "answer_correct_rate": correct / len(test),
        "samples": samples,
        "pipeline": (
            "3 wide seeds -> if max agreement >=2 and majority equals exact D7 candidate, "
            "return d7_consensus_solved (ok=True only if unanimous); otherwise use D7 candidate "
            "enumeration to verify/correct and return d7_verified_solved; no candidates -> d7_inconsistent."
        ),
    }
    print("counts", counts, "coverage", out["answer_coverage"], "accuracy", out["answer_correct_rate"])
    # Unified router check on a sample and on a verified fallback case.
    u = UnifiedDialogueManager.from_default_checkpoints()
    sample_prompt = samples.get("d7_consensus_solved", samples.get("d7_verified_solved"))["prompt"]
    uc = u.handle(sample_prompt)
    out["unified_router"] = {"intent": uc.intent, "active": u.active, "answer": uc.answer}
    uw = u.handle("왜?")
    out["d7_followup_stays_d7"] = u.active == "d7" and uw.task == "korean_dihedral_induction"
    ug = u.handle("도와줘")
    out["unified_help_has_d7"] = "D7 이동·반사 규칙 귀납" in ug.reply
    u.handle("초기화")
    out["reset_clears_d7"] = u.d7.last_answer is None and u.active is None
    print("unified", out["unified_router"], out["unified_help_has_d7"], out["d7_followup_stays_d7"], out["reset_clears_d7"])
    path = Path("results/hangul_core/e49_d7_verified_dialogue/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)


if __name__ == "__main__":
    main()
