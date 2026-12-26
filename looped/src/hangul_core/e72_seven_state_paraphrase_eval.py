"""E72: five Korean paraphrase styles for the four 7-state rule families."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .affine_dialogue import AFFINE_NAMES, make_affine_prompt
from .affine_induction import affine_split, build_affine_episodes
from .atomic_program_induction import AtomicProgramInducer
from .dihedral_dialogue import D7_NAMES, make_d7_prompt
from .dihedral_induction import build_dihedral_episodes, dihedral_split
from .program_dialogue import make_program_prompt
from .seven_state_paraphrase import (
    canonicalize_paraphrase,
    parse_paraphrase_prompt,
    paraphrase_variants,
)
from .tool_sequence_composer import TOOL_NAMES, build_unary_tool_registry
from .tool_sequence_dialogue import make_sequence_prompt
from .unified_dialogue import UnifiedDialogueManager


def main() -> None:
    rng = random.Random(72)
    samples = {}
    for fam in ("affine", "d7", "program", "toolseq"):
        rows = []
        for _ in range(20):
            before = tuple(rng.sample(range(7), 3))
            after = tuple(rng.randrange(7) for _ in range(3))
            q = rng.choice([x for x in range(7) if x not in before])
            rows.append((before, after, q))
        samples[fam] = rows
    out = {
        "experiment": "hangul_core_e72_seven_state_paraphrase",
        "roundtrip": {},
        "families": ("affine", "d7", "program", "toolseq"),
    }
    total = ok = 0
    for fam, rows in samples.items():
        fam_ok = 0
        for before, after, q in rows:
            for i, text in enumerate(paraphrase_variants(fam, before, after, q)):
                total += 1
                try:
                    got = parse_paraphrase_prompt(text, fam)
                    info = canonicalize_paraphrase(text)
                except Exception:
                    got = None
                    info = None
                good = got == (before, after, q) and info is not None and info[0] == fam
                if good:
                    ok += 1
                    fam_ok += 1
        out["roundtrip"][fam] = {"n": len(rows) * 5, "ok": fam_ok}
        print("roundtrip", fam, fam_ok, "/", len(rows) * 5, flush=True)
    out["roundtrip_total"] = {"n": total, "ok": ok}

    # End-to-end Unified routing for one valid example per family, all 5 styles.
    u = UnifiedDialogueManager.from_default_checkpoints()
    reg = build_unary_tool_registry()
    # affine x+1, D7 shift+1
    valid = {
        "affine": ((0, 1), (1, 2), 2),
        "d7": ((0, 1), (1, 2), 2),
    }
    # atomic program: add3, mul3, sq; before=(4,6), query=3
    ind = AtomicProgramInducer(3)
    ht = next(h for h in ind.hypotheses if h.program == ("add3", "mul3", "sq"))
    valid["program"] = ((4, 6), (ht.values[4], ht.values[6]), 3)
    # tool sequence: seq_add1 then seq_mul2
    from .tools import ToolCall
    def seqvals(seq):
        out = []
        for x in range(7):
            v = x
            for name in seq:
                v = int(reg.call(ToolCall(name, {"x": v})).output)
            out.append(v)
        return tuple(out)
    fn = seqvals(("seq_add1", "seq_mul2"))
    valid["toolseq"] = ((0, 1, 2), (fn[0], fn[1], fn[2]), 4)
    expected_answers = {
        "affine": AFFINE_NAMES[3], "d7": D7_NAMES[3],
        "program": None, "toolseq": AFFINE_NAMES[fn[4]],
    }
    route_results = {}
    for fam, (before, after, q) in valid.items():
        fam_counts = {"active_family": 0, "attempts": 0}
        answers = []
        for text in paraphrase_variants(fam, before, after, q):
            fam_counts["attempts"] += 1
            t = u.handle(text)
            if u.active == fam:
                fam_counts["active_family"] += 1
            if expected_answers[fam] is not None:
                fam_counts["correct_on_solved_like"] = fam_counts.get("correct_on_solved_like", 0) + int(
                    t.answer == expected_answers[fam]
                )
            answers.append(t.intent)
        route_results[fam] = {**fam_counts, "intents": answers}
        print("route", fam, fam_counts, answers, flush=True)
    out["route"] = route_results
    out["route_n"] = sum(v["attempts"] for v in route_results.values())
    out["route_active_family"] = sum(v["active_family"] for v in route_results.values())
    path = Path("results/hangul_core/e72_seven_state_paraphrase/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["roundtrip_total"], ensure_ascii=False), "route",
          out["route_active_family"], "/", out["route_n"])
    print("WROTE", path)


if __name__ == "__main__":
    main()
