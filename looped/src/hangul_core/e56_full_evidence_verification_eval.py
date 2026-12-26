"""E56: full-evidence permutation neural answer verification/fallback via ToolRegistry."""
from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace

from .e34_partial_dialogue_eval import _episodes, _prompt
from .unified_dialogue import UnifiedDialogueManager


def main() -> None:
    rng = random.Random(54)
    u = UnifiedDialogueManager.from_default_checkpoints()
    out = {"experiment": "hangul_core_e56_full_evidence_verification", "by_n": {}}
    prompt_e5 = None
    for n in (5, 6):
        names = _ANSWER_NAMES(n)
        sample = rng.sample(_episodes(n), 200)
        stats = {"n": len(sample), "solved": 0, "correct": 0,
                 "verification_tool_events": 0}
        for e in sample:
            perm, q = e.permutation, e.query_state
            others = [s for s in range(n) if s != q]
            before, after = others, [perm[s] for s in others]
            if n == 5 and prompt_e5 is None:
                prompt_e5 = _prompt(n, before, after, q)
            count_before = len(u.korean.tool_events)
            t = u.handle(_prompt(n, before, after, q))
            stats["verification_tool_events"] += len(u.korean.tool_events) - count_before
            stats["solved"] += int(t.intent == "permutation_solved")
            stats["correct"] += int(t.intent == "permutation_solved" and t.answer == names[e.target])
        out["by_n"][str(n)] = stats
        print(n, stats)
    # Synthetic corrupted neural outputs: the exact candidate tool should recover.
    original5 = u.korean.systems[5]

    class _NeuralFail:
        def answer(self, canonical):
            return SimpleNamespace(ok=False)

    u.handle("초기화")
    u.korean.systems[5] = _NeuralFail()
    tf = u.handle(prompt_e5)
    out["neural_fail_fallback"] = {"intent": tf.intent, "answer": tf.answer,
                                   "ok": tf.ok}
    u.korean.systems[5] = original5
    u.handle("초기화")
    # A deliberately wrong neural answer with ok=True.
    correct5 = tf.answer

    class _NeuralWrong:
        def answer(self, canonical):
            return SimpleNamespace(ok=True, answer_id=0, answer="가짜답",
                                   thought="가짜 생각", completion="<생각>가짜</생각><답>가짜답</답>")

    u.korean.systems[5] = _NeuralWrong()
    tw = u.handle(prompt_e5)
    out["neural_wrong_fallback"] = {"intent": tw.intent, "answer": tw.answer,
                                     "ok": tw.ok, "expected": correct5}
    u.korean.systems[5] = original5
    path = Path("results/hangul_core/e56_full_evidence_verification/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("fallback", out["neural_fail_fallback"], out["neural_wrong_fallback"])
    print("WROTE", path)


def _ANSWER_NAMES(n):
    from .korean_permutation_induction import state_names_for
    return state_names_for(n)


if __name__ == "__main__":
    main()
