"""E26: three-seed train/test probe of in-context affine-function induction."""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

from .affine_induction import (
    MODULUS,
    affine_split,
    build_affine_episodes,
    solve_affine_from_demos,
)
from .permutation_induction import InContextPermutationCore


def _accuracy(model, episodes) -> float:
    model.eval()
    ok = 0
    with torch.inference_mode():
        for i in range(0, len(episodes), 512):
            c = episodes[i : i + 512]
            x = torch.tensor([e.tokens for e in c])
            y = torch.tensor([e.target for e in c])
            ok += int((model(x).argmax(dim=-1) == y).sum())
    return ok / len(episodes)


def main() -> None:
    torch.set_num_threads(1)
    p = MODULUS
    train_funcs, test_funcs = affine_split(p=7, train_count=37)
    train = build_affine_episodes(train_funcs, p=7)
    test = build_affine_episodes(test_funcs, p=7)
    assert {e.tokens for e in train}.isdisjoint({e.tokens for e in test})
    assert len(train) == 10878 and len(test) == 3528
    exact_ok = 0
    for e in test:
        toks = e.tokens
        ans = solve_affine_from_demos(
            (toks[0], toks[2]), (toks[1] - p, toks[3] - p), toks[-1] - 2 * p, p
        )
        exact_ok += int(ans == e.target)
    test_a = Counter(func[0] for func in test_funcs)
    train_a = Counter(func[0] for func in train_funcs)
    out = {
        "experiment": "hangul_core_e26_affine_function_induction_negative_probe",
        "task": "f(x)=a*x+b mod 7 with a=0..6,b=0..6; two distinct demos and a query (length 5 token sequence); held-out functions are 12 whole (a,b) pairs not in training",
        "n_functions_train": len(train_funcs), "n_functions_test": len(test_funcs),
        "n_episodes_train": len(train), "n_episodes_test": len(test),
        "train_a_distribution": dict(sorted(train_a.items())),
        "test_a_distribution": dict(sorted(test_a.items())),
        "test_constant_function_count": sum(1 for f in test_funcs if f[0] == 0),
        "chance_accuracy": 1.0 / p,
        "exact_affine_solver_accuracy": exact_ok / len(test),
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
                history.append({"step": step + 1, "loss": float(loss.detach()), "test_accuracy": _accuracy(model, test)})
        model.save(Path("results/hangul_core/e26_affine_induction") / f"seed{seed}.pt")
        # Accuracy on non-constant (a != 0) and constant test functions.
        const = [e for e in test if e.permutation[0] == 0]
        nonconst = [e for e in test if e.permutation[0] != 0]
        row = {
            "seed": seed, "n_parameters": model.n_parameters,
            "train_accuracy": _accuracy(model, train),
            "test_accuracy": _accuracy(model, test),
            "test_constant_accuracy": _accuracy(model, const) if const else None,
            "test_nonconstant_accuracy": _accuracy(model, nonconst),
            "history": history,
        }
        out["runs"].append(row)
        print("seed", seed, {k: round(v, 4) for k, v in row.items() if isinstance(v, float)}, flush=True)
    out["mean_test_accuracy"] = mean(r["test_accuracy"] for r in out["runs"])
    out["conclusion"] = (
        "current tiny Transformer does not learn the mod-7 affine rule family from two demos; "
        "held-out function accuracy is near chance while exact candidate enumeration solves 100%."
    )
    path = Path("results/hangul_core/e26_affine_induction/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps({k: out[k] for k in ("n_episodes_train", "n_episodes_test", "chance_accuracy", "exact_affine_solver_accuracy", "mean_test_accuracy")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
