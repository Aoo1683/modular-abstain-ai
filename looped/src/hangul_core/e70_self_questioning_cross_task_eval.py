"""E70: inject synthetic verification failures across all five main tasks and
measure the informative-tool self-questioning loop correctness/latency."""
from __future__ import annotations

import json
import statistics
import time
from collections import Counter
from pathlib import Path

from .box_data import load_box_benchmark
from .branch_data import load_branch_benchmark
from .bracket_data import load_bracket_benchmark
from .data import load_color_benchmark
from .dialogue import DialogueTurn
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
    out = {"experiment": "hangul_core_e70_self_questioning_cross_task", "by_task": {}}
    all_times = []
    for task, bm in bms.items():
        ts = Counter()
        times = []
        for e in bm.ood_eval:
            fake = DialogueTurn(
                "verification_failed", "의도적으로 주입한 검증 실패",
                task=task, answer=None, ok=False,
            )
            t0 = time.perf_counter()
            turn = u._tool_after_verification_failure(e.prompt, fake)
            dt = time.perf_counter() - t0
            times.append(dt)
            all_times.append(dt)
            ts["n"] += 1
            ts[f"intent_{turn.intent}"] += 1
            if turn.intent == "tool_answer" and turn.answer == str(e.answer):
                ts["correct"] += 1
            sq = u.last_self_question
            if sq is not None and sq.status == "solved":
                ts["loop_solved"] += 1
                ts["one_step"] += int(len(sq.attempts) == 1)
                ts["exact_solver_method"] += int(
                    bool(sq.attempts) and sq.attempts[0].method == "exact_task_solver"
                )
        ts["median_ms"] = statistics.median(times) * 1000
        ts["p95_ms"] = sorted(times)[int(0.95 * (len(times) - 1))] * 1000
        ts["max_ms"] = max(times) * 1000
        out["by_task"][task] = dict(ts)
        print(task, dict(ts), flush=True)
    count_keys = ("n", "intent_tool_answer", "correct", "loop_solved",
                  "one_step", "exact_solver_method")
    out["totals"] = {
        key: sum(v.get(key, 0) for v in out["by_task"].values())
        for key in count_keys
    }
    out["all_n"] = len(all_times)
    out["all_success_correct"] = sum(
        v.get("correct", 0) for v in (out["by_task"].values())
    )
    out["all_median_ms"] = statistics.median(all_times) * 1000
    out["all_p95_ms"] = sorted(all_times)[int(0.95 * (len(all_times) - 1))] * 1000
    out["all_max_ms"] = max(all_times) * 1000
    path = Path("results/hangul_core/e70_self_questioning_cross_task/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("all_n", "all_success_correct", "all_median_ms", "all_p95_ms", "all_max_ms")}, ensure_ascii=False))
    print("WROTE", path)


if __name__ == "__main__":
    main()
