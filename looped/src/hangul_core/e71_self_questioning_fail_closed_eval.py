"""E71: fail-closed behavior when the informative self-questioning tool is down."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .box_data import load_box_benchmark
from .branch_data import load_branch_benchmark
from .bracket_data import load_bracket_benchmark
from .data import load_color_benchmark
from .number_data import load_number_benchmark
from .tools import ToolResult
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
    failed_prompts = []
    for task, bm in bms.items():
        for e in bm.ood_eval:
            if not u.main.systems[task].answer(e.prompt).ok:
                failed_prompts.append((task, e))
    original = u.tools._tools["exact_task_solver"]

    def outage(arguments):
        return ToolResult(False, error="simulated exact_task_solver outage")

    u.tools.register("exact_task_solver", original[0], outage)
    stats = Counter()
    try:
        for task, e in failed_prompts:
            turn = u.handle(e.prompt)
            stats[turn.intent] += 1
            stats["answer_none"] += int(turn.answer is None)
            stats["wrong_answer"] += int(turn.answer is not None and turn.answer != str(e.answer))
            sq = u.last_self_question
            if sq is not None:
                stats[f"sq_{sq.status}"] += 1
                stats[f"term_{sq.termination}"] += 1
                stats["sq_attempts_" + str(len(sq.attempts))] += 1
            if u.tool_events and u.tool_events[-1]["next_intent"] == "tool_failed":
                stats["tool_failed_event"] += 1
    finally:
        u.tools._tools["exact_task_solver"] = original
    # Restored path still works for one failure.
    task, e = failed_prompts[0]
    restored = u.handle(e.prompt)
    out = {
        "experiment": "hangul_core_e71_self_questioning_fail_closed",
        "natural_failure_prompts": len(failed_prompts),
        "simulated_outage": dict(stats),
        "restored_intent": restored.intent,
        "restored_correct": restored.answer == str(e.answer),
    }
    path = Path("results/hangul_core/e71_self_questioning_fail_closed/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("WROTE", path)


if __name__ == "__main__":
    main()
