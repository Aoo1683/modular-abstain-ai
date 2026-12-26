"""E50: verification failure -> external exact_task_solver tool call evaluation."""
from __future__ import annotations

import json
from pathlib import Path

from .box_data import load_box_benchmark
from .branch_data import load_branch_benchmark
from .bracket_data import load_bracket_benchmark
from .data import load_color_benchmark
from .number_data import load_number_benchmark
from .tools import ToolCall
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
    out = {"experiment": "hangul_core_e50_tool_call_protocol", "by_task": {}}
    tool_checked = tool_correct = 0
    total_fail = answered = correct = 0
    for task, bm in bms.items():
        task_answer = task_correct = 0
        ev = bm.ood_eval
        # Tool correctness check across a small sample from each task.
        for e in ev[:20]:
            tr = u.tools.call(ToolCall("exact_task_solver", {"task": task, "prompt": e.prompt}))
            tool_checked += 1
            tool_correct += int(tr.ok and tr.output == str(e.answer))
        fails = []
        for e in ev:
            ans = u.main.systems[task].answer(e.prompt)
            if ans.ok:
                continue
            fails.append(e)
            t = u.handle(e.prompt)
            total_fail += 1
            answered += int(t.intent == "tool_answer")
            correct += int(t.intent == "tool_answer" and t.answer == str(e.answer))
            task_answer += int(t.intent == "tool_answer")
            task_correct += int(t.intent == "tool_answer" and t.answer == str(e.answer))
        # A normal passing prompt for each task should not emit a tool call.
        normal = next((e for e in ev if u.main.systems[task].answer(e.prompt).ok), None)
        normal_intent = normal_tool = None
        if normal is not None:
            nt = u.handle(normal.prompt)
            normal_intent = nt.intent
            normal_tool = u.last_tool_call
        out["by_task"][task] = {
            "failures": len(fails),
            "tool_answer_intent": task_answer,
            "tool_answer_correct": task_correct,
            "normal_prompt_intent": normal_intent,
            "normal_prompt_tool_call": normal_tool.to_dict() if normal_tool else None,
        }
        print(task, "fail", len(fails), "normal", normal_intent, normal_tool, flush=True)
    out["tool_direct_check"] = {"checked": tool_checked, "correct": tool_correct}
    out["failure_cases"] = {
        "system_failed": total_fail, "tool_answer_intent": answered, "tool_answer_correct": correct,
    }
    out["note"] = (
        "On main-dialogue verification_failed, UnifiedDialogueManager emits ToolCall "
        "exact_task_solver and uses the registry result; if unavailable it reports tool_failed with answer=None."
    )
    path = Path("results/hangul_core/e50_tool_protocol/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps({"tool_direct_check": out["tool_direct_check"], "failure_cases": out["failure_cases"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
