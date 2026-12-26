"""E75: tool_failed now returns probe/recovery paths; '다시 시도' retries."""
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
    failed = []
    for task, bm in bms.items():
        for e in bm.ood_eval:
            if not u.main.systems[task].answer(e.prompt).ok:
                failed.append((task, e))
    original = u.tools._tools["exact_task_solver"]

    def outage(arguments):
        return ToolResult(False, error="simulated exact_task_solver outage")

    stats = Counter()
    for task, e in failed:
        u.tools.register("exact_task_solver", original[0], outage)
        t = u.handle(e.prompt)
        stats["failed_attempts"] += 1
        stats["tool_failed"] += int(t.intent == "tool_failed")
        stats["answer_none"] += int(t.answer is None)
        stats["probe_in_reply"] += int("대안 질문(probe)" in t.reply)
        stats["recovery_path_in_reply"] += int("복구 경로" in t.reply)
        stats["pending_recovery_set"] += int(u.pending_recovery is not None)
        rec = u.last_recovery
        stats["recovery_has_probe"] += int(bool(rec and rec["probe"]))
        stats["recovery_paths_at_least_3"] += int(bool(rec and len(rec["paths"]) >= 3))
        # Restore the tool and ask the offered recovery phrase.
        u.tools._tools["exact_task_solver"] = original
        t2 = u.handle("다시 시도")
        stats["retry_attempts"] += 1
        stats["retry_tool_answer"] += int(t2.intent == "tool_answer")
        stats["retry_correct"] += int(t2.answer == str(e.answer))
        stats["retry_pending_cleared"] += int(u.pending_recovery is None)
    u.tools._tools["exact_task_solver"] = original
    out = {
        "experiment": "hangul_core_e75_tool_failed_recovery",
        "natural_failure_prompts": len(failed),
        "stats": dict(stats),
        "retry_phrase": "다시 시도",
    }
    path = Path("results/hangul_core/e75_tool_failed_recovery/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("WROTE", path)


if __name__ == "__main__":
    main()
