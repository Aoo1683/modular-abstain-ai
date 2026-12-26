"""E29: dropout regularization on the D7 dihedral induction split."""
from __future__ import annotations

import json
import random
from pathlib import Path
from statistics import mean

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
    train_funcs, test_funcs = dihedral_split(p=7, train_count=10)
    train = build_dihedral_episodes(train_funcs, p=7)
    test = build_dihedral_episodes(test_funcs, p=7)
    test_shift = [e for e in test if e.permutation[0] == 1]
    test_reflect = [e for e in test if e.permutation[0] == 6]
    out = {
        "experiment": "hangul_core_e29_dropout_dihedral_induction",
        "setup": "same split/data/model as E27, dropout=0.2 in the Transformer encoder, 2500 steps",
        "dropout": 0.2,
        "train_functions": [list(f) for f in train_funcs],
        "test_functions": [list(f) for f in test_funcs],
        "runs": [],
    }
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        random.seed(seed)
        model = InContextPermutationCore(n_states=7, max_pos=5, dropout=0.2)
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
        path = Path("results/hangul_core/e29_dropout_dihedral")
        path.mkdir(parents=True, exist_ok=True)
        model.save(path / f"seed{seed}.pt")
        row = {
            "seed": seed, "n_parameters": model.n_parameters,
            "train_accuracy": _acc(model, train),
            "test_accuracy": _acc(model, test),
            "test_shift_accuracy": _acc(model, test_shift),
            "test_reflection_accuracy": _acc(model, test_reflect),
            "history": history,
        }
        out["runs"].append(row)
        print("seed", seed, {k: round(v, 4) for k, v in row.items() if isinstance(v, float)}, flush=True)
    out["mean_test_accuracy"] = mean(r["test_accuracy"] for r in out["runs"])
    out["reference_e27_mean_test_accuracy"] = 0.6309523809523809
    summary_path = Path("results/hangul_core/e29_dropout_dihedral/summary.json")
    summary_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", summary_path)
    print("mean test", out["mean_test_accuracy"], "E27 reference", out["reference_e27_mean_test_accuracy"])


if __name__ == "__main__":
    main()
