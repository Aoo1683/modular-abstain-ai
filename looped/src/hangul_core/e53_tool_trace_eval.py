"""E53: structured tool trace and CLI display on a real verification-failure case."""
from __future__ import annotations

import io
import json
from pathlib import Path

from .bracket_data import load_bracket_benchmark
from .chat_cli import run_cli
from .unified_dialogue import UnifiedDialogueManager


def main() -> None:
    u = UnifiedDialogueManager.from_default_checkpoints()
    bm = load_bracket_benchmark(style="compact")
    failed = next(
        e for e in bm.ood_eval
        if not u.main.systems["bracket_depth"].answer(e.prompt).ok
    )
    t = u.handle(failed.prompt)
    events = u.tool_events
    out = {
        "experiment": "hangul_core_e53_tool_trace",
        "intent": t.intent,
        "tool_event_count": len(events),
        "tool_event": events[0] if events else None,
        "gold": str(failed.answer),
        "answer": t.answer,
    }
    assert len(events) == 1 and events[0]["call"]["name"] == "exact_task_solver"
    assert events[0]["next_intent"] == "tool_answer"
    # Run the CLI with the same kind of prompt and inspect the printed trace line.
    u2 = UnifiedDialogueManager.from_default_checkpoints()
    buf = io.StringIO()
    run_cli(u2, in_stream=[failed.prompt, "초기화"], out_stream=buf, show_banner=False)
    text = buf.getvalue()
    out["cli_has_tool_call_line"] = "도구 호출:" in text and "exact_task_solver" in text
    out["cli_excerpt"] = "\n".join(text.splitlines()[:6])
    u2.handle("초기화")
    out["reset_clears_tool_events"] = u2.tool_events == []
    print({k: out[k] for k in ("intent", "tool_event_count", "cli_has_tool_call_line", "reset_clears_tool_events")})
    path = Path("results/hangul_core/e53_tool_trace/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)


if __name__ == "__main__":
    main()
