"""E36: validation-function early stopping for D7 induction (test never used for selection)."""
from __future__ import annotations

import copy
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
    train10, test_funcs = dihedral_split(p=7, train_count=10, seed=20261226)
    val_funcs = [(1, 6), (6, 1)]
    assert all(f in train10 for f in val_funcs)
    train_funcs = [f for f in train10 if f not in val_funcs]
    assert len(train_funcs) == 8
    train = build_dihedral_episodes(train_funcs, p=7)
    val = build_dihedral_episodes(val_funcs, p=7)
    test = build_dihedral_episodes(test_funcs, p=7)
    assert len(train) == 8 * 294 and len(val) == 2 * 294 and len(test) == 4 * 294
    out = {
        "experiment": "hangul_core_e36_validation_early_stopping_d7",
        "design": (
            "E27 D7 train10/test4; hold out one shift (1,6) and one reflection (6,1) "
            "from training as validation → train8/val2/test4. Checkpoints every 250 steps; "
            "choose highest validation accuracy (earliest tie); test is evaluated only for reporting."
        ),
        "train_functions": [list(f) for f in train_funcs],
        "val_functions": [list(f) for f in val_funcs],
        "test_functions": [list(f) for f in test_funcs],
        "runs": [],
    }
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        random.seed(seed)
        model = InContextPermutationCore(n_states=7, max_pos=5)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        gen = torch.Generator().manual_seed(seed)
        snapshots = []
        best_val = -1.0
        best_step = None
        best_state = None
        for step in range(2500):
            idx = torch.randint(0, len(train), (128,), generator=gen).tolist()
            c = [train[i] for i in idx]
            x = torch.tensor([e.tokens for e in c])
            y = torch.tensor([e.target for e in c])
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (step + 1) % 250 == 0:
                va = _acc(model, val)
                ta = _acc(model, test)
                snapshots.append({"step": step + 1, "val_accuracy": va, "test_accuracy": ta})
                if va > best_val:
                    best_val = va
                    best_step = step + 1
                    best_state = copy.deepcopy(model.state_dict())
        if best_state is not None:
            model.load_state_dict(best_state)
        selected_test = _acc(model, test)
        final_test = snapshots[-1]["test_accuracy"] if snapshots else None
        oracle = max(snapshots, key=lambda s: s["test_accuracy"]) if snapshots else None
        row = {
            "seed": seed,
            "best_val_accuracy": best_val,
            "best_val_step": best_step,
            "selected_test_accuracy": selected_test,
            "final_step_test_accuracy": final_test,
            "oracle_best_test_step": oracle["step"] if oracle else None,
            "oracle_best_test_accuracy": oracle["test_accuracy"] if oracle else None,
            "snapshots": snapshots,
        }
        out["runs"].append(row)
        print("seed", seed, {k: row[k] for k in (
            "best_val_accuracy", "best_val_step", "selected_test_accuracy",
            "final_step_test_accuracy", "oracle_best_test_accuracy",
        )}, flush=True)
    out["summary"] = {
        "mean_selected_test_accuracy": mean(r["selected_test_accuracy"] for r in out["runs"]),
        "mean_final_step_test_accuracy": mean(r["final_step_test_accuracy"] for r in out["runs"]),
        "mean_best_val_accuracy": mean(r["best_val_accuracy"] for r in out["runs"]),
        "mean_oracle_test_accuracy_DIAGNOSTIC_ONLY": mean(r["oracle_best_test_accuracy"] for r in out["runs"]),
    }
    path = Path("results/hangul_core/e36_validation_early_stopping/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
