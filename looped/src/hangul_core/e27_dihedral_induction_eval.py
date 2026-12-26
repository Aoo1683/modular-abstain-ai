"""E27: three-seed dihedral (shift/reflection) function induction probe."""
from __future__ import annotations

import json
import random
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

from .affine_induction import apply_affine
from .dihedral_induction import (
    build_dihedral_episodes,
    dihedral_split,
    solve_dihedral_from_demos,
)
from .permutation_induction import InContextPermutationCore


def _acc(model, episodes) -> float:
    if not episodes:
        return 0.0
    model.eval()
    ok = 0
    with torch.inference_mode():
        for i in range(0, len(episodes), 512):
            c = episodes[i : i + 512]
            x = torch.tensor([e.tokens for e in c])
            y = torch.tensor([e.target for e in c])
            ok += int((model(x).argmax(-1) == y).sum())
    return ok / len(episodes)


def main() -> None:
    torch.set_num_threads(1)
    p = 7
    train_funcs, test_funcs = dihedral_split(p=p, train_count=10)
    train = build_dihedral_episodes(train_funcs, p=p)
    test = build_dihedral_episodes(test_funcs, p=p)
    assert len(train) == 2940 and len(test) == 1176
    assert {e.tokens for e in train}.isdisjoint({e.tokens for e in test})
    exact = 0
    for e in test:
        t = e.tokens
        ans = solve_dihedral_from_demos((t[0], t[2]), (t[1] - p, t[3] - p), t[-1] - 2 * p, p)
        exact += int(ans == e.target)
    test_shift = [e for e in test if e.permutation[0] == 1]
    test_reflect = [e for e in test if e.permutation[0] == p - 1]
    out = {
        "experiment": "hangul_core_e27_dihedral_function_induction",
        "task": "f(x)=x+k or f(x)=k-x mod7 (14 functions); two demos and a query; train 10 functions, held out 4 whole functions",
        "train_functions": [list(f) for f in train_funcs],
        "test_functions": [list(f) for f in test_funcs],
        "n_episodes_train": len(train), "n_episodes_test": len(test),
        "test_shift_function_count": sum(1 for f in test_funcs if f[0] == 1),
        "test_reflection_function_count": sum(1 for f in test_funcs if f[0] == p - 1),
        "chance_accuracy": 1.0 / p,
        "exact_dihedral_solver_accuracy": exact / len(test),
        "runs": [],
    }
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        random.seed(seed)
        model = InContextPermutationCore(n_states=7, max_pos=5)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        gen = torch.Generator().manual_seed(seed)
        history = []
        for step in range(2500):
            idx = torch.randint(0, len(train), (128,), generator=gen).tolist()
            c = [train[i] for i in idx]
            x = torch.tensor([e.tokens for e in c])
            y = torch.tensor([e.target for e in c])
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (step + 1) % 500 == 0:
                history.append({"step": step + 1, "loss": float(loss.detach()), "test_accuracy": _acc(model, test)})
        model.save(Path("results/hangul_core/e27_dihedral_induction") / f"seed{seed}.pt")
        seen = [e for e in test if e.query_seen]
        unseen = [e for e in test if not e.query_seen]
        row = {
            "seed": seed, "n_parameters": model.n_parameters,
            "train_accuracy": _acc(model, train), "test_accuracy": _acc(model, test),
            "test_seen_query_accuracy": _acc(model, seen),
            "test_unseen_query_accuracy": _acc(model, unseen),
            "test_shift_accuracy": _acc(model, test_shift),
            "test_reflection_accuracy": _acc(model, test_reflect),
            "history": history,
        }
        out["runs"].append(row)
        print("seed", seed, {k: round(v, 4) for k, v in row.items() if isinstance(v, float)}, flush=True)
    out["mean_test_accuracy"] = mean(r["test_accuracy"] for r in out["runs"])
    path = Path("results/hangul_core/e27_dihedral_induction/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps({k: out[k] for k in ("n_episodes_train", "n_episodes_test", "chance_accuracy", "exact_dihedral_solver_accuracy", "mean_test_accuracy")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
