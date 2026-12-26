"""E74: clarify_rule_family -> user names family -> resume original prompt."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .affine_dialogue import AFFINE_NAMES
from .atomic_program_induction import AtomicProgramInducer
from .dihedral_dialogue import D7_NAMES
from .seven_state_paraphrase import PARAPHRASE_FAMILIES, paraphrase_variants
from .tool_sequence_composer import build_unary_tool_registry
from .tools import ToolCall
from .unified_dialogue import UnifiedDialogueManager


def main() -> None:
    ind = AtomicProgramInducer(3)
    ht = next(h for h in ind.hypotheses if h.program == ("add3", "mul3", "sq"))
    reg = build_unary_tool_registry()
    fn = []
    for x in range(7):
        v = x
        for name in ("seq_add1", "seq_mul2"):
            v = int(reg.call(ToolCall(name, {"x": v})).output)
        fn.append(v)
    valid = {
        "affine": ((0, 1), (1, 2), 2),
        "d7": ((0, 1), (1, 2), 2),
        "program": ((4, 6), (ht.values[4], ht.values[6]), 3),
        "toolseq": ((0, 1, 2), (fn[0], fn[1], fn[2]), 4),
    }
    expected = {
        "affine": AFFINE_NAMES[3], "d7": D7_NAMES[3],
        "toolseq": AFFINE_NAMES[fn[4]],
    }
    labels = {
        "affine": "일차함수", "d7": "이동·반사",
        "program": "원자 프로그램", "toolseq": "도구 조합",
    }
    phrases = {
        "affine": "일차함수 규칙", "d7": "이동·반사 규칙",
        "program": "원자 규칙", "toolseq": "도구 조합 규칙",
    }
    u = UnifiedDialogueManager.from_default_checkpoints()
    stats = Counter()
    examples = []
    for a in PARAPHRASE_FAMILIES:
        before, after, q = valid[a]
        for b in PARAPHRASE_FAMILIES:
            if a == b:
                continue
            text = paraphrase_variants(a, before, after, q)[1]
            text += f"\n참고: 이 규칙은 {phrases[b]}일 수도 있습니다."
            u.handle("초기화")
            t1 = u.handle(text)
            stats["clarify_prompt"] += 1
            stats["clarify_returned"] += int(t1.intent == "clarify_rule_family")
            stats["pending_set"] += int(u.pending_clarification is not None)
            t2 = u.handle(labels[a])
            stats["label_reply"] += 1
            stats["resumed_family"] += int(u.active == a)
            stats["resolved_after_clarify"] += int(
                t2.intent not in ("parse_error", "unsupported", "clarify_rule_family")
            )
            if a in expected:
                stats["expected_answer_correct"] += int(t2.answer == expected[a])
            examples.append({"base": a, "mixed": b, "first_intent": t1.intent,
                             "resumed_active": u.active, "second_intent": t2.intent,
                             "second_answer": t2.answer})
    out = {"experiment": "hangul_core_e74_clarification_followup",
           "n": len(examples), "stats": dict(stats), "examples": examples[:6]}
    path = Path("results/hangul_core/e74_clarification_followup/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["stats"], ensure_ascii=False, indent=2))
    print("examples", examples)
    print("WROTE", path)


if __name__ == "__main__":
    main()
