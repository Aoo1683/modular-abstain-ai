"""E62: Unified Korean dialogue for tool-sequence composition with active probes."""
from __future__ import annotations

import json
import random
from collections import Counter
from itertools import product
from pathlib import Path

from .affine_dialogue import AFFINE_NAMES
from .tool_sequence_composer import TOOL_NAMES, build_unary_tool_registry
from .tool_sequence_dialogue import make_sequence_prompt
from .unified_dialogue import UnifiedDialogueManager


def _values(registry, sequence):
    from .tools import ToolCall
    out = []
    for x in range(7):
        v = x
        for name in sequence:
            v = int(registry.call(ToolCall(name, {"x": v})).output)
        out.append(v)
    return tuple(out)


def main() -> None:
    reg = build_unary_tool_registry()
    single = {_values(reg, (n,)) for n in TOOL_NAMES}
    by = {}
    for depth in (2, 3):
        for seq in product(TOOL_NAMES, repeat=depth):
            fn = _values(reg, seq)
            if fn not in single and fn not in by:
                by[fn] = seq
    targets = list(by.items())
    rng = random.Random(61)
    u = UnifiedDialogueManager.from_default_checkpoints()
    counts = Counter()
    initial_solved = initial_correct = 0
    probe_resolved = probe_correct = 0
    probes = 0
    max_probes = 0
    for fn, seq in targets:
        before = rng.sample(range(7), 3)
        q = rng.choice([x for x in range(7) if x not in before])
        turn = u.handle(make_sequence_prompt(before, [fn[x] for x in before], q))
        if turn.intent == "tool_sequence_solved":
            initial_solved += 1
            initial_correct += int(turn.answer == AFFINE_NAMES[fn[q]])
        steps = 0
        while turn.intent == "tool_sequence_ambiguous" and steps < 6:
            x = u.toolseq.last_probe_state
            steps += 1
            probes += 1
            turn = u.handle(f"{AFFINE_NAMES[x]}→{AFFINE_NAMES[fn[x]]}")
        max_probes = max(max_probes, steps)
        counts[turn.intent] += 1
        if turn.intent == "tool_sequence_solved":
            if steps:
                probe_resolved += 1
                probe_correct += int(turn.answer == AFFINE_NAMES[fn[q]])
        else:
            raise AssertionError((seq, turn.intent, turn.reply))
    out = {
        "experiment": "hangul_core_e62_tool_sequence_dialogue",
        "n": len(targets),
        "initial_solved": initial_solved,
        "initial_correct": initial_correct,
        "final_counts": dict(counts),
        "final_solved": counts.get("tool_sequence_solved", 0),
        "probe_resolved": probe_resolved,
        "probe_correct": probe_correct,
        "probes_total": probes,
        "max_probes_per_target": max_probes,
        "event_kind_counts": dict(Counter(e.get("kind") for e in u.tool_events)),
    }
    print(json.dumps(out, ensure_ascii=False), flush=True)
    path = Path("results/hangul_core/e62_tool_sequence_dialogue/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)


if __name__ == "__main__":
    main()
