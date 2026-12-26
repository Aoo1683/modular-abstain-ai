"""E30: multi-split reliability audit for D7 in-context function induction."""
from __future__ import annotations

import json
import random
from pathlib import Path
from statistics import mean, pstdev

import torch
import torch.nn.functional as F

from .dihedral_induction import build_dihedral_episodes, dihedral_split
from .permutation_induction import InContextPermutationCore


def _acc(model, episodes) -> float:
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
    split_seeds = [20261226, 20261227, 20261228]
    out = {
        "experiment": "hangul_core_e30_d7_multisplit_reliability",
        "setup": "D7 (14 functions), random 10 train / 4 held out, three split seeds; each split trains seeds 0-2 for 1500 steps with the E27 model (dropout 0, 69,063 params).",
        "split_seeds": split_seeds,
        "runs": [],
    }
    all_acc = []
    for split_seed in split_seeds:
        train_funcs, test_funcs = dihedral_split(p=7, train_count=10, seed=split_seed)
        train = build_dihedral_episodes(train_funcs, p=7)
        test = build_dihedral_episodes(test_funcs, p=7)
        split_row = {
            "split_seed": split_seed,
            "train_functions": [list(f) for f in train_funcs],
            "test_functions": [list(f) for f in test_funcs],
            "seeds": [],
        }
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            random.seed(seed)
            model = InContextPermutationCore(n_states=7, max_pos=5)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            gen = torch.Generator().manual_seed(seed)
            for _ in range(1500):
                idx = torch.randint(0, len(train), (128,), generator=gen).tolist()
                c = [train[i] for i in idx]
                x = torch.tensor([e.tokens for e in c])
                y = torch.tensor([e.target for e in c])
                loss = F.cross_entropy(model(x), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            acc = _acc(model, test)
            all_acc.append(acc)
            split_row["seeds"].append({
                "seed": seed, "train_accuracy": _acc(model, train),
                "test_accuracy": acc, "n_parameters": model.n_parameters,
            })
            print("split", split_seed, "seed", seed, "test", round(acc, 4), flush=True)
        split_row["mean_test_accuracy"] = mean(r["test_accuracy"] for r in split_row["seeds"])
        split_row["std_test_accuracy"] = pstdev(r["test_accuracy"] for r in split_row["seeds"])
        out["runs"].append(split_row)
    out["summary"] = {
        "n_runs": len(all_acc),
        "mean_accuracy": mean(all_acc),
        "std_across_runs": pstdev(all_acc),
        "min_accuracy": min(all_acc),
        "max_accuracy": max(all_acc),
        "per_split_mean": [r["mean_test_accuracy"] for r in out["runs"]],
        "chance_accuracy": 1 / 7,
    }
    path = Path("results/hangul_core/e30_d7_multisplit/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
