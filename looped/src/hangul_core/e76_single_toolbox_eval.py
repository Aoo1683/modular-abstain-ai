"""E76: verify all dialogue modules share the Unified main ToolRegistry."""
from __future__ import annotations

import json
from pathlib import Path

from .affine_dialogue import AFFINE_NAMES
from .tool_sequence_composer import TOOL_NAMES, build_unary_tool_registry
from .tools import ToolCall
from .unified_dialogue import UnifiedDialogueManager


def main() -> None:
    u = UnifiedDialogueManager.from_default_checkpoints()
    checks = {
        "tool_count_after_merge": len(u.tools.names()),
        "seq_tools_in_main": all(n in u.tools.names() for n in TOOL_NAMES),
        "toolseq_registry_is_main": u.toolseq.registry is u.tools,
        "toolseq_composer_registry_is_main": u.toolseq.composer.registry is u.tools,
        "affine_tools_is_main": u.affine.tools is u.tools,
        "d7_tools_is_main": u.d7.tools is u.tools,
        "korean_tools_is_main": u.korean.tools is u.tools,
        "program_tools_is_main": u.program.tools is u.tools,
        "program_promoter_registry_is_main": u.program.promoter.registry is u.tools,
    }
    # direct seq tool call through the main registry
    r = u.tools.call(ToolCall("seq_add1", {"x": 0}))
    checks["seq_add1_call_ok"] = bool(r.ok and r.output == "1")
    # a real tool-sequence dialogue prompt via main registry-backed toolseq
    reg = build_unary_tool_registry()
    fn = []
    for x in range(7):
        v = x
        for name in ("seq_add1", "seq_mul2"):
            v = int(reg.call(ToolCall(name, {"x": v})).output)
        fn.append(v)
    prompt = (
        "도구 조합 규칙을 예시로 알려줄게.\n상태 수: 7\n"
        f"예시: 영→{AFFINE_NAMES[fn[0]]}, 일→{AFFINE_NAMES[fn[1]]}, 이→{AFFINE_NAMES[fn[2]]}\n"
        f"질문: 사 다음은?\n"
    )
    t = u.handle(prompt)
    checks["toolseq_dialogue_intent"] = t.intent
    checks["toolseq_dialogue_answer_correct"] = t.answer == AFFINE_NAMES[fn[4]]
    checks["toolseq_trace_events"] = len(u.toolseq.tool_events)
    checks["unified_tool_events_after"] = len(u.tool_events)
    out = {"experiment": "hangul_core_e76_single_toolbox", "checks": checks}
    path = Path("results/hangul_core/e76_single_toolbox/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("WROTE", path)


if __name__ == "__main__":
    main()
