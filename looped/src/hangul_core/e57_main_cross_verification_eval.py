"""E57: exact_task_solver cross-verification of every main solve answer."""
from __future__ import annotations

import json
from pathlib import Path

from .box_data import load_box_benchmark
from .branch_data import load_branch_benchmark
from .bracket_data import load_bracket_benchmark
from .data import load_color_benchmark
from .number_data import load_number_benchmark
from .unified_dialogue import UnifiedDialogueManager


def main() -> None:
    bms = {
        "color_rewrite": load_color_benchmark(style="compact", train_per_length=48, eval_per_answer=16),
        "box_move": load_box_benchmark(style="compact", train_per_length=48, eval_per_answer=16),
        "color_branch": load_branch_benchmark(style="compact"),
        "number_mod10": load_number_benchmark(style="compact"),
        "bracket_depth": load_bracket_benchmark(style="compact"),
    }
    u = UnifiedDialogueManager.from_default_checkpoints()
    out = {"experiment": "hangul_core_e57_main_cross_verification", "by_task": {}}
    totals = {"n": 0, "internal_ok": 0, "solve": 0, "tool_answer": 0,
              "verified_correction": 0, "correct": 0, "tool_events": 0}
    for task, bm in bms.items():
        stats = {"n": len(bm.ood_eval), "internal_ok": 0, "solve": 0,
                 "tool_answer": 0, "verified_correction": 0, "correct": 0}
        before_events = len(u.tool_events)
        for e in bm.ood_eval:
            internal = u.main.systems[task].answer(e.prompt)
            stats["internal_ok"] += int(internal.ok)
            turn = u.handle(e.prompt)
            if turn.intent in ("solve", "tool_answer", "verified_correction"):
                stats["correct"] += int(str(turn.answer) == str(e.answer))
            for key in ("solve", "tool_answer", "verified_correction"):
                stats[key] += int(turn.intent == key)
        stats["tool_events"] = len(u.tool_events) - before_events
        out["by_task"][task] = stats
        for k in totals:
            if k == "n": totals[k] += stats[k]
            elif k == "tool_events": totals[k] += stats[k]
            else: totals[k] += stats[k]
        print(task, stats, flush=True)
    out["totals"] = totals
    out["strict_correct_rate"] = totals["correct"] / totals["n"]
    assert totals["correct"] == totals["n"] == 2176
    assert totals["verified_correction"] == 0
    path = Path("results/hangul_core/e57_main_cross_verification/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TOTALS", totals)
    print("WROTE", path)


if __name__ == "__main__":
    main()
