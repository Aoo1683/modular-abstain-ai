"""E69: verify that main verification failures are now routed through
the BudgetedSelfQuestioningLoop with exact_task_solver as its one-step method."""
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
    stats = Counter()
    n = 0
    t0 = time.perf_counter()
    for task, bm in bms.items():
        for e in bm.ood_eval:
            n += 1
            turn = u.handle(e.prompt)
            if turn.intent == "tool_answer":
                stats["tool_answer"] += 1
                sq = u.last_self_question
                if sq is not None and sq.status == "solved":
                    stats["loop_solved"] += 1
                    stats["correct"] += int(sq.answer == str(e.answer))
                    stats["one_step"] += int(len(sq.attempts) == 1)
                    stats["exact_solver_method"] += int(
                        bool(sq.attempts) and sq.attempts[0].method == "exact_task_solver"
                    )
                    stats["singleton_termination"] += int(sq.termination == "singleton_union")
                else:
                    stats["loop_not_solved"] += 1
            elif turn.intent == "solve":
                stats["solve"] += 1
            else:
                stats["other"] += 1
    out = {
        "experiment": "hangul_core_e69_self_questioning_integration",
        "stats": dict(stats),
        "elapsed_seconds": time.perf_counter() - t0,
        "n": n,
    }
    path = Path("results/hangul_core/e69_self_questioning_integration/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("WROTE", path)


if __name__ == "__main__":
    main()
