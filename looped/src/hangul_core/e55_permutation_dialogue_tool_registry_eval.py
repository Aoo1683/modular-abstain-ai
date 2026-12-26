"""E55: n=5/n=6 partial-permutation dialogue via permutation_candidate_search tool."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .e34_partial_dialogue_eval import _episodes, _prompt
from .korean_permutation_induction import state_names_for
from .permutation_evidence import analyze_partial_permutation
from .unified_dialogue import UnifiedDialogueManager


def main() -> None:
    u = UnifiedDialogueManager.from_default_checkpoints()
    rng = random.Random(53)
    out = {"experiment": "hangul_core_e55_permutation_dialogue_tool_registry", "by_n": {}}
    for n in (5, 6):
        names = state_names_for(n)
        sample = rng.sample(_episodes(n), 200)
        stats = {"n": len(sample), "ambiguous": 0, "tool_events": 0,
                 "resolved": 0, "correct": 0}
        for e in sample:
            perm, q = e.permutation, e.query_state
            others = [s for s in range(n) if s != q]
            k = n - 2
            before, after = others[:k], [perm[s] for s in others[:k]]
            t = u.handle(_prompt(n, before, after, q))
            if t.intent != "permutation_ambiguous":
                raise AssertionError((n, t.intent, t.reply))
            stats["ambiguous"] += 1
            ev = u.korean.tool_events
            if not ev or ev[-1]["call"]["name"] != "permutation_candidate_search":
                raise AssertionError("missing permutation_candidate_search event")
            stats["tool_events"] += 1
            ctx = u.korean.pending_partial
            st = analyze_partial_permutation(ctx.demo_before, ctx.demo_after, q, n)
            probe = st.probe_state
            # The unified route should keep this arrow follow-up in Korean dialogue.
            t2 = u.handle(f"{names[probe]}→{names[perm[probe]]}")
            stats["resolved"] += int(t2.intent == "permutation_solved")
            stats["correct"] += int(t2.answer == names[perm[q]])
        out["by_n"][str(n)] = stats
        print(n, stats)
    out["unified_tool_events_total"] = len(u.tool_events)
    path = Path("results/hangul_core/e55_permutation_dialogue_tool_registry/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path, "events", len(u.tool_events))


if __name__ == "__main__":
    main()
