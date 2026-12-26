"""E60: atomic-program induction dialogue, promotion, tell-tale follow-up and trace."""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from .affine_dialogue import AFFINE_NAMES
from .atomic_program_induction import AtomicProgramInducer
from .program_dialogue import make_program_prompt
from .tools import ToolCall
from .unified_dialogue import UnifiedDialogueManager


def main() -> None:
    ind = AtomicProgramInducer(max_depth=3)
    aff = {tuple((a * x + b) % 7 for x in range(7)) for a in range(7) for b in range(7)}
    non = [h for h in ind.hypotheses if h.values not in aff]
    rng = random.Random(58)
    targets = rng.sample(non, 700)
    u = UnifiedDialogueManager.from_default_checkpoints()
    counts = Counter()
    promoted = 0
    followup_checked = followup_correct = 0
    for ti, target in enumerate(targets):
        sr = random.Random(1000 + ti)
        obs = sr.sample(range(7), 2)
        q = sr.choice([x for x in range(7) if x not in obs])
        prompt = make_program_prompt(obs, [target.values[x] for x in obs], q)
        turn = u.handle(prompt)
        steps = 0
        while turn.intent == "program_ambiguous" and steps < 8:
            x = u.program.last_probe_state
            if x is None:
                break
            steps += 1
            turn = u.handle(f"{AFFINE_NAMES[x]}→{AFFINE_NAMES[target.values[x]]}")
        counts[turn.intent] += 1
        if turn.intent == "program_solved":
            if turn.answer != AFFINE_NAMES[target.values[q]]:
                raise AssertionError((ti, turn.answer, target.values[q]))
            if u.program.last_promoted_name is not None:
                promoted += 1
                if followup_checked < 40:
                    q2 = (q + 1) % 7
                    tr = u.handle(f"그 규칙으로 {AFFINE_NAMES[q2]} 다음은?")
                    followup_checked += 1
                    followup_correct += int(
                        tr.intent == "induced_rule_applied"
                        and tr.answer == AFFINE_NAMES[target.values[q2]]
                    )
    out = {
        "experiment": "hangul_core_e60_program_dialogue",
        "n": len(targets),
        "intent_counts": dict(counts),
        "promoted_count": promoted,
        "followup_checked": followup_checked,
        "followup_correct": followup_correct,
        "event_kind_counts": dict(Counter(e.get("kind") for e in u.tool_events)),
        "promoted_tools_before_reset": len(u.program.promoter.promoted),
        "active_after_solve": u.active,
    }
    print(json.dumps({k: v for k, v in out.items() if k != "event_kind_counts"}, ensure_ascii=False), flush=True)
    # Reset should demote all invented tools and clear the trace.
    u.handle("초기화")
    out["after_reset_promoted_tools"] = len(u.program.promoter.promoted)
    out["after_reset_tool_events"] = len(u.tool_events)
    out["after_reset_active"] = u.active
    path = Path("results/hangul_core/e60_program_dialogue/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RESET", out["after_reset_promoted_tools"], out["after_reset_tool_events"], out["after_reset_active"])
    print("WROTE", path)


if __name__ == "__main__":
    main()
