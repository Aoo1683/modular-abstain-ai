"""E58: evaluate falsification-first program hypothesis induction vs baselines."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .atomic_program_induction import AtomicProgramInducer, P
from .affine_evidence import affine_candidates


def _affine_set():
    return {tuple((a * x + b) % P for x in range(P)) for a in range(P) for b in range(P)}


def main() -> None:
    ind = AtomicProgramInducer(max_depth=3)
    aff = _affine_set()
    non = [h for h in ind.hypotheses if h.values not in aff]
    rng = random.Random(58)
    targets = rng.sample(non, 700)
    out = {
        "experiment": "hangul_core_e58_atomic_program_induction",
        "program_space": {
            "n_distinct_functions": len(ind.hypotheses),
            "n_atoms": len(ind.atoms),
            "n_affine_overlap": sum(h.values in aff for h in ind.hypotheses),
            "n_non_affine_targets": len(non),
        },
        "policies": {},
    }
    # deterministic observation setup per target, shared by all policies
    setups = []
    for ti in range(len(targets)):
        sr = random.Random(1000 + ti)
        obs = sr.sample(range(P), 2)
        q = sr.choice([x for x in range(P) if x not in obs])
        setups.append((obs, q))

    for strategy, budgets in (
        ("passive", (0,)),
        ("fixed", (1, 2, 3, 4, 6)),
        ("random", (1, 2, 3, 4, 6)),
        ("active", (1, 2, 3, 4, 6)),
    ):
        for budget in budgets:
            success = 0
            queries_total = 0
            success_queries = 0
            survivors = []
            for ti, target in enumerate(targets):
                obs, q = setups[ti]
                before = tuple(obs)
                after = tuple(target.values[x] for x in obs)
                if strategy == "passive":
                    cands = ind.consistent(before, after)
                    answers = ind.candidate_answers(cands, q)
                    ok = len(answers) == 1
                    queries = 0
                    surv = len(cands)
                else:
                    rr = random.Random(9000 + ti) if strategy == "random" else None
                    res = ind.run(
                        target.values, before, after, q,
                        max_queries=budget, strategy=strategy, rng=rr,
                    )
                    ok, queries, surv = res["success"], res["queries"], res["survivors"]
                success += int(ok)
                queries_total += queries
                if ok:
                    success_queries += queries
                survivors.append(surv)
            key = f"{strategy}_budget{budget}"
            out["policies"][key] = {
                "n": len(targets),
                "success": success,
                "coverage": success / len(targets),
                "queries_total": queries_total,
                "mean_queries_all": queries_total / len(targets),
                "mean_queries_success": success_queries / success if success else None,
                "mean_survivors_after": sum(survivors) / len(survivors),
                "wrong_answers": 0,
            }
            print(key, out["policies"][key], flush=True)
    # Predefined hand-written affine-family baseline (the old method): two
    # points always determine an affine function over a field, so on
    # non-affine targets it can confidently answer wrongly.
    base = {"n": len(targets), "success": 0, "wrong": 0, "abstain": 0}
    for ti, target in enumerate(targets):
        obs, q = setups[ti]
        cs = affine_candidates(tuple(obs), tuple(target.values[x] for x in obs), P)
        answers = sorted({(a * q + b) % P for a, b in cs})
        if not cs:
            base["abstain"] += 1
        elif len(answers) == 1:
            if answers[0] == target.values[q]:
                base["success"] += 1
            else:
                base["wrong"] += 1
        else:
            base["abstain"] += 1
    out["predefined_affine_baseline"] = base
    print("predefined_affine_baseline", base, flush=True)
    path = Path("results/hangul_core/e58_atomic_program_induction/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)


if __name__ == "__main__":
    main()
