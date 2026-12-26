"""E68: self-questioning with an informative internal tool resolves main failures."""
from __future__ import annotations

import json
import time
from collections import Counter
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
    stats = {"n": 0, "solve": 0, "tool_answer": 0, "other": 0,
             "failed_correct": 0, "failed_wrong": 0, "failed_no_answer": 0,
             "failed_tool_events": 0}
    by_task = {}
    t0 = time.perf_counter()
    for task, bm in bms.items():
        ts = Counter()
        for e in bm.ood_eval:
            before_events = len(u.tool_events)
            turn = u.handle(e.prompt)
            stats["n"] += 1
            if turn.intent == "solve":
                stats["solve"] += 1
                ts["solve"] += 1
            elif turn.intent == "tool_answer":
                stats["tool_answer"] += 1
                ts["tool_answer"] += 1
                events = u.tool_events[before_events:]
                stats["failed_tool_events"] += len(events)
                if turn.answer == str(e.answer):
                    stats["failed_correct"] += 1
                elif turn.answer is None:
                    stats["failed_no_answer"] += 1
                else:
                    stats["failed_wrong"] += 1
            else:
                stats["other"] += 1
                ts["other"] += 1
        by_task[task] = dict(ts)
    elapsed = time.perf_counter() - t0
    out = {
        "experiment": "hangul_core_e68_informative_tool_self_questioning",
        "n": stats["n"],
        "main_direct_solve": stats["solve"],
        "verification_failed_informative_tool_self_question": stats["tool_answer"],
        "other": stats["other"],
        "failed_correct": stats["failed_correct"],
        "failed_wrong": stats["failed_wrong"],
        "failed_no_answer": stats["failed_no_answer"],
        "mean_tool_events_per_failure": stats["failed_tool_events"] / max(1, stats["tool_answer"]),
        "baseline_immediate_user_questions": stats["tool_answer"],
        "self_questioning_user_questions": 0,
        "user_questions_saved": stats["tool_answer"],
        "by_task": by_task,
        "all_ood_elapsed_seconds": elapsed,
        "note": (
            "The information-bearing subquestion is delegated to exact_task_solver; "
            "without such an independent tool E66/E67 showed no question reduction."
        ),
    }
    path = Path("results/hangul_core/e68_informative_tool_self_questioning/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("WROTE", path)


if __name__ == "__main__":
    main()
