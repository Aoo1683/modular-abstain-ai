"""E46: evaluate 'say I don't know' when the default dialogue verifier fails."""
from __future__ import annotations

import json
from pathlib import Path

from .box_data import load_box_benchmark
from .branch_data import load_branch_benchmark
from .bracket_data import load_bracket_benchmark
from .data import load_color_benchmark
from .dialogue import LimitedDialogueManager
from .number_data import load_number_benchmark


def main() -> None:
    benchmarks = {
        "color_rewrite": load_color_benchmark(style="compact", train_per_length=48, eval_per_answer=16),
        "box_move": load_box_benchmark(style="compact", train_per_length=48, eval_per_answer=16),
        "color_branch": load_branch_benchmark(style="compact"),
        "number_mod10": load_number_benchmark(style="compact"),
        "bracket_depth": load_bracket_benchmark(style="compact"),
    }
    manager = LimitedDialogueManager.from_default_checkpoints()
    out = {"experiment": "hangul_core_e46_honest_abstention_eval", "by_task": {}}
    totals = {"checked": 0, "system_verified": 0, "system_failed": 0,
              "failed_to_verification_failed_intent": 0, "failed_answer_is_none": 0}
    for task, bm in benchmarks.items():
        examples = bm.ood_eval
        n_checked = n_ok = n_fail = n_intent = n_answer_none = 0
        examples_failed = []
        for e in examples:
            ans = manager.systems[task].answer(e.prompt)
            n_checked += 1
            if ans.ok:
                n_ok += 1
                continue
            n_fail += 1
            t = manager.handle(e.prompt)
            if t.intent == "verification_failed" and t.ok is False:
                n_intent += 1
            if t.answer is None:
                n_answer_none += 1
            examples_failed.append({
                "prompt": e.prompt,
                "intent": t.intent, "answer": t.answer,
                "reply_start": t.reply[:120],
            })
        out["by_task"][task] = {
            "checked": n_checked, "system_verified": n_ok, "system_failed": n_fail,
            "failed_to_verification_failed_intent": n_intent,
            "failed_answer_is_none": n_answer_none,
            "examples_failed": examples_failed[:5],
        }
        totals["checked"] += n_checked
        totals["system_verified"] += n_ok
        totals["system_failed"] += n_fail
        totals["failed_to_verification_failed_intent"] += n_intent
        totals["failed_answer_is_none"] += n_answer_none
        print(task, out["by_task"][task]["checked"], n_ok, n_fail, n_intent, n_answer_none, flush=True)
    out["totals"] = totals
    out["abstention_policy"] = (
        "A failed verifier result returns intent verification_failed, ok=False, answer=None, "
        "and a Korean reply that explicitly says it cannot confirm and does not know. "
        "Quiz generation now samples only verifier-passing examples."
    )
    path = Path("results/hangul_core/e46_honest_abstention/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps(totals, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
