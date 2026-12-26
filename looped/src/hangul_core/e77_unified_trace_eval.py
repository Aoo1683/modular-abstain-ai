"""E77: unified trace schema, kinds, and real wall-clock latency measurement."""
from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

from .affine_dialogue import AFFINE_NAMES
from .atomic_program_induction import AtomicProgramInducer
from .bracket_data import load_bracket_benchmark
from .program_dialogue import make_program_prompt
from .tools import ToolResult
from .unified_dialogue import UnifiedDialogueManager


REQUIRED = {"seq", "turn", "kind", "source", "name", "status", "latency_ms", "cost_units", "details"}


def main() -> None:
    u = UnifiedDialogueManager.from_default_checkpoints()
    ind = AtomicProgramInducer(3)
    target = next(h for h in ind.hypotheses if h.program == ("add3", "mul3", "sq"))
    turn = u.handle(make_program_prompt((4, 6), [target.values[x] for x in (4, 6)], 3))
    for _ in range(8):
        if turn.intent != "program_ambiguous":
            break
        x = u.program.last_probe_state
        turn = u.handle(f"{AFFINE_NAMES[x]}→{AFFINE_NAMES[target.values[x]]}")
    program_solved = turn.intent == "program_solved"
    name = u.program.last_promoted_name
    followed = None
    if name:
        followed = u.handle("그 규칙으로 사 다음은?")
    kinds_program = sorted({r["kind"] for r in u.trace})
    # failure flow
    u.handle("초기화")
    bm = load_bracket_benchmark(style="compact")
    failed = next(e for e in bm.ood_eval if not u.main.systems["bracket_depth"].answer(e.prompt).ok)
    original = u.tools._tools["exact_task_solver"]
    u.tools.register(
        "exact_task_solver", original[0],
        lambda arguments: ToolResult(False, error="simulated outage"),
    )
    tf = u.handle(failed.prompt)
    u.tools._tools["exact_task_solver"] = original
    tr = u.handle("다시 시도")
    kinds_all = sorted({r["kind"] for r in u.trace})
    all_fields = sum(1 for r in u.trace if REQUIRED <= set(r))
    seq_ok = [r["seq"] for r in u.trace] == list(range(len(u.trace)))
    lats = [r["latency_ms"] for r in u.trace if r["source"] == "registry_call"]
    turn_lats = [t["latency_ms"] for t in u.trace_turns]
    out = {
        "experiment": "hangul_core_e77_unified_trace",
        "program_solved": program_solved,
        "program_followup_intent": followed.intent if followed else None,
        "kinds_after_program": kinds_program,
        "kinds_after_all": kinds_all,
        "failure_intent": tf.intent,
        "retry_intent": tr.intent,
        "n_trace_records": len(u.trace),
        "n_trace_turns": len(u.trace_turns),
        "all_records_have_required_fields": all_fields == len(u.trace),
        "seq_contiguous": seq_ok,
        "source_counts": dict(Counter(r["source"] for r in u.trace)),
        "kind_counts": dict(Counter(r["kind"] for r in u.trace)),
        "n_latency_samples": len(lats),
        "latency_ms_median": statistics.median(lats),
        "latency_ms_p95": sorted(lats)[int(0.95 * (len(lats) - 1))],
        "latency_ms_max": max(lats),
        "turn_latency_ms_median": statistics.median(turn_lats),
        "turn_latency_ms_p95": sorted(turn_lats)[int(0.95 * (len(turn_lats) - 1))],
        "trace_summary": u.trace_summary(),
        "call_history_len": len(u.tools.call_history),
    }
    path = Path("results/hangul_core/e77_unified_trace/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("WROTE", path)


if __name__ == "__main__":
    main()
