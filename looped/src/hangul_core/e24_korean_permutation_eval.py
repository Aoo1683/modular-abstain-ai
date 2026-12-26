"""E24: Korean-surface evaluation of the n=5 in-context permutation induction core."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from .korean_permutation_induction import (
    STATE_NAMES,
    KoreanPermutationInductionSystem,
    parse_korean_prompt,
    prompt_from_tokens,
)
from .permutation_induction import build_permutation_episodes, permutation_split


def main() -> None:
    train_perms, test_perms = permutation_split(n_states=5, train_count=96)
    test = build_permutation_episodes(test_perms, n_states=5)
    prompts = [prompt_from_tokens(e.tokens) for e in test]
    parsed = [parse_korean_prompt(p) for p in prompts]
    roundtrip_ok = all(p.tokens == e.tokens for p, e in zip(parsed, test))
    rows = []
    for seed in (0, 1, 2):
        system = KoreanPermutationInductionSystem.from_checkpoint(
            f"results/hangul_core/e23_permutation_induction_n5/seed{seed}.pt"
        )
        correct = 0
        ok_count = 0
        for e, p in zip(test, prompts):
            ans = system.answer(p)
            correct += int(ans.answer == STATE_NAMES[e.target])
            ok_count += int(ans.ok)
        rows.append({
            "seed": seed, "n": len(test),
            "korean_end_to_end_accuracy": correct / len(test),
            "local_consistency_rate": ok_count / len(test),
        })
        if seed == 0:
            sample = system.answer(prompts[0])
            sample_payload = {
                "prompt": prompts[0], "answer": sample.answer,
                "thought": sample.thought, "completion": sample.completion,
                "ok": sample.ok, "gold": STATE_NAMES[test[0].target],
            }
        print("seed", seed, rows[-1], flush=True)
    summary = {
        "experiment": "hangul_core_e24_korean_surface_n5_permutation_induction",
        "n_heldout_permutations": len(test_perms),
        "n_test_episodes": len(test),
        "parser_token_roundtrip_rate": 1.0 if roundtrip_ok else 0.0,
        "state_names": list(STATE_NAMES),
        "runs": rows,
        "mean_korean_end_to_end_accuracy": mean(r["korean_end_to_end_accuracy"] for r in rows),
        "sample": sample_payload,
        "definition": "Korean prompt (예시 state→state pairs + 질문 state 다음은?) parsed to role-tagged tokens; tiny n=5 core; answer rendered with <생각>…</생각><답>…</답> and checked only against local demo consistency.",
        "limitations": [
            "fixed Korean prompt template and fixed names",
            "local consistency is necessary, not a complete external verifier",
            "template thought is not learned explanation",
            "single round evaluation, no dialogue integration yet",
        ],
    }
    path = Path("results/hangul_core/e24_korean_permutation/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps({"roundtrip": roundtrip_ok, "mean": summary["mean_korean_end_to_end_accuracy"], "sample": sample_payload}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
