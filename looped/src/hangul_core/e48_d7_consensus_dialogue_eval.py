"""E48: runtime Korean D7 dialogue with the 3-seed agreement threshold."""
from __future__ import annotations

import json
from pathlib import Path

from .dihedral_dialogue import D7_NAMES, DihedralConsensusDialogue, make_d7_prompt
from .dihedral_induction import build_dihedral_episodes, dihedral_split


def _prompt_and_targets(e):
    t = e.tokens
    before = (int(t[0]), int(t[2]))
    after = (int(t[1]) - 7, int(t[3]) - 7)
    query = int(t[-1]) - 14
    return make_d7_prompt(before, after, query), D7_NAMES[e.target]


def main() -> None:
    _tr, tef = dihedral_split(p=7, train_count=10)
    test = build_dihedral_episodes(tef, p=7)
    out = {"experiment": "hangul_core_e48_d7_consensus_dialogue", "thresholds": {}}
    for threshold in (2, 3):
        d = DihedralConsensusDialogue.from_wide_d7_checkpoints(threshold=threshold)
        solved = correct = abstained = wrong_answer = 0
        sample = None
        for i, e in enumerate(test):
            prompt, target = _prompt_and_targets(e)
            t = d.handle(prompt)
            if t.intent == "d7_consensus_solved":
                solved += 1
                correct += int(t.answer == target)
                wrong_answer += int(t.answer != target)
                if i == 0:
                    sample = {"prompt": prompt, "reply": t.reply, "gold": target}
            elif t.intent == "d7_abstain":
                abstained += 1
                assert t.answer is None
            else:
                raise AssertionError(t)
        out["thresholds"][str(threshold)] = {
            "n": len(test), "solved": solved,
            "coverage": solved / len(test),
            "accuracy_on_solved": correct / solved if solved else None,
            "abstained": abstained, "wrong_answer": wrong_answer,
            "sample": sample,
        }
        print("threshold", threshold, json.dumps(
            {k: v for k, v in out["thresholds"][str(threshold)].items() if k != "sample"},
            ensure_ascii=False))
    # A quick malformed / insufficient-evidence check.
    d = DihedralConsensusDialogue.from_wide_d7_checkpoints(threshold=2)
    one = "이동·반사 규칙을 예시로 알려줄게.\n상태 수: 7\n예시: 해→달\n질문: 별 다음은?\n"
    t = d.handle(one)
    out["one_demo"] = {"intent": t.intent, "answer": t.answer, "ok": t.ok}
    path = Path("results/hangul_core/e48_d7_consensus_dialogue/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print("one_demo", out["one_demo"])


if __name__ == "__main__":
    main()
