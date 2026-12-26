"""E32: noise/changed-evidence checks for the Korean permutation-induction gate."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .korean_induction_dialogue import KoreanInductionDialogue
from .korean_permutation_induction import (
    STATE_NAMES_BY_N,
    make_korean_prompt,
    parse_korean_prompt,
    prompt_from_tokens,
    state_names_for,
)
from .permutation_induction import (
    build_permutation_episodes,
    build_sampled_permutation_episodes,
    permutation_split,
)


def _episodes(n: int):
    if n == 5:
        _tr, te = permutation_split(n_states=5, train_count=96)
        return build_permutation_episodes(te, n_states=5)
    _tr, te = permutation_split(n_states=6, train_count=600)
    return build_sampled_permutation_episodes(te, n_states=6, orders_per_pair=1, seed=202)


def main() -> None:
    rng = random.Random(32)
    dialogue = KoreanInductionDialogue.from_checkpoints()
    out = {"experiment": "hangul_core_e32_permutation_evidence_gate_noise", "by_n": {}}
    for n in (5, 6):
        names = state_names_for(n)
        sys = dialogue.systems[n]
        all_eps = _episodes(n)
        sample = rng.sample(all_eps, min(2000, len(all_eps)))
        clean_ok = 0
        clean_consistent = 0
        clean_conf = []
        coll_detected = 0
        coll_checked = 0
        consistent_ok = 0
        adapted = 0
        original = 0
        cons_conf = []
        dialogue_abstain = 0
        dialogue_checked = 0
        for i, e in enumerate(sample):
            prompt = prompt_from_tokens(e.tokens, n_states=n, state_names=names)
            parsed = parse_korean_prompt(prompt, n_states=n, state_names=names)
            ans = sys.answer(prompt)
            clean_ok += int(ans.answer_id == e.target)
            clean_consistent += int(ans.ok)
            clean_conf.append(ans.confidence)
            before, after = list(parsed.demo_before), list(parsed.demo_after)
            j = rng.randrange(len(before))
            # Collision corruption: two distinct demo inputs get the same output.
            coll_after = list(after)
            coll_after[j] = coll_after[(j + 1) % len(coll_after)]
            coll_prompt = make_korean_prompt(before, coll_after, parsed.query_state, state_names=names)
            coll_ans = sys.answer(coll_prompt)
            coll_detected += int(not coll_ans.ok)
            coll_checked += 1
            if i < 200:
                turn = dialogue.handle(coll_prompt)
                dialogue_abstain += int(turn.intent == "permutation_inconsistent" and turn.answer is None)
                dialogue_checked += 1
            # Changed-evidence corruption: replace one output with the previously
            # unused output.  The result is still a complete partial permutation,
            # so local consistency alone cannot certify it.
            missing_outputs = [v for v in range(n) if v not in set(after)]
            if missing_outputs:
                new_after = list(after)
                new_after[j] = missing_outputs[0]
                new_prompt = make_korean_prompt(before, new_after, parsed.query_state, state_names=names)
                new_ans = sys.answer(new_prompt)
                consistent_ok += int(new_ans.ok)
                cons_conf.append(new_ans.confidence)
                g_map = dict(zip(before, new_after))
                missing_inputs = [v for v in range(n) if v not in set(before)]
                if missing_inputs:
                    remaining = [v for v in range(n) if v not in set(new_after)]
                    if remaining:
                        g_map[missing_inputs[0]] = remaining[0]
                expected_changed = g_map.get(parsed.query_state)
                adapted += int(new_ans.answer_id == expected_changed)
                original += int(new_ans.answer_id == e.target)
        m = len(sample)
        out["by_n"][str(n)] = {
            "n": m,
            "clean_accuracy": clean_ok / m,
            "clean_consistency_rate": clean_consistent / m,
            "mean_confidence_clean": sum(clean_conf) / m,
            "collision": {
                "n": coll_checked,
                "detected_rate": coll_detected / coll_checked,
                "dialogue_abstain_rate": dialogue_abstain / dialogue_checked if dialogue_checked else None,
            },
            "changed_consistent_evidence": {
                "n": m,
                "consistency_rate": consistent_ok / m,
                "adapted_accuracy_to_new_rule": adapted / m,
                "accuracy_to_original_gold": original / m,
                "mean_confidence": sum(cons_conf) / len(cons_conf) if cons_conf else None,
            },
        }
        print(n, json.dumps(out["by_n"][str(n)], ensure_ascii=False), flush=True)
    path = Path("results/hangul_core/e32_noise_gate/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)


if __name__ == "__main__":
    main()
