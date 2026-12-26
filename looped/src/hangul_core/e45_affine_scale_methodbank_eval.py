"""E45: affine scale ladder summary + exact hypothesis-search / active evidence."""
from __future__ import annotations

import json
import random
from pathlib import Path
from statistics import mean

from .affine_evidence import affine_answer_candidates, affine_probe_state
from .affine_induction import affine_split, build_affine_episodes, solve_affine_from_demos


def main() -> None:
    root = Path(".")
    e26 = json.loads((root / "results/hangul_core/e26_affine_induction/summary.json").read_text(encoding="utf-8"))
    e44 = json.loads((root / "results/hangul_core/e44_wide_affine/summary.json").read_text(encoding="utf-8"))
    out = {
        "experiment": "hangul_core_e45_affine_scale_methodbank",
        "scale_ladder_official": {
            "tiny_69063": {
                "individual": [r["test_accuracy"] for r in e26["runs"]],
                "mean": mean(r["test_accuracy"] for r in e26["runs"]),
            },
            "wide_269191": {
                "individual": [r["test_accuracy"] for r in e44["runs"]],
                "mean": e44["mean_test_accuracy"],
            },
            "exploratory_1M_seed0": {
                "test_accuracy": 0.285, "note": "d_model256, FFN512, 2 layers, 2500 steps, seed0 only; exploratory run, checkpoint not saved"
            },
        },
        "method_bank": {},
    }
    _train, test_funcs = affine_split(p=7, train_count=37)
    test = build_affine_episodes(test_funcs, p=7)
    # Exact candidate enumeration baseline on all E26 test epiosdes.
    exact = 0
    for e in test:
        t = e.tokens
        ans = solve_affine_from_demos((t[0], t[2]), (t[1] - 7, t[3] - 7), t[-1] - 14, 7)
        exact += int(ans == e.target)
    out["method_bank"]["exact_two_demo_solver_accuracy"] = exact / len(test)
    # One-demo partial evidence + active second observation.
    rng = random.Random(45)
    sample = rng.sample(test, 1000)
    initial_sizes = []
    query_seen = 0
    probes_needed = 0
    resolved = 0
    for e in sample:
        t = e.tokens
        x1, y1, query = int(t[0]), int(t[1]) - 7, int(t[-1]) - 14
        cands, answers = affine_answer_candidates((x1,), (y1,), query, 7)
        initial_sizes.append(len(answers))
        if query == x1:
            query_seen += 1
            resolved += int(answers == (e.target,))
            continue
        u = affine_probe_state((x1,), query, 7)
        assert u is not None
        a, b = e.permutation
        y_u = (a * u + b) % 7
        cands2, answers2 = affine_answer_candidates((x1, u), (y1, y_u), query, 7)
        probes_needed += 1
        resolved += int(len(cands2) == 1 and answers2 == (e.target,))
    out["method_bank"]["one_demo_active_probe"] = {
        "n": len(sample),
        "mean_initial_candidate_answers": sum(initial_sizes) / len(sample),
        "query_already_observed": query_seen,
        "probes_used": probes_needed,
        "resolved_correctly_rate": resolved / len(sample),
    }
    # exact solver accuracy on the same sample (for context)
    out["method_bank"]["note"] = (
        "exact candidate enumeration exploits the known affine family; it is a symbolic method, not a neural model. "
        "The active one-demo procedure can only ask once for affine because two distinct points determine a,b uniquely."
    )
    path = root / "results/hangul_core/e45_affine_scale_methodbank/summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps(out["scale_ladder_official"], ensure_ascii=False, indent=2))
    print(json.dumps(out["method_bank"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
