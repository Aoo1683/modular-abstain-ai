"""E44: wide model on the hard E26 affine function-induction task (negative probe)."""
from __future__ import annotations

import json
import random
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

from .affine_induction import affine_split, build_affine_episodes
from .ensemble_gate import agreement_gate_summary
from .permutation_induction import InContextPermutationCore


def main() -> None:
    torch.set_num_threads(1)
    train_funcs, test_funcs = affine_split(p=7, train_count=37)
    train = build_affine_episodes(train_funcs, p=7)
    test = build_affine_episodes(test_funcs, p=7)
    x = torch.tensor([e.tokens for e in test])
    y = torch.tensor([e.target for e in test])
    cfg = dict(n_states=7, max_pos=5, d_model=128, n_heads=8, d_ff=256, n_layers=2)
    out = {
        "experiment": "hangul_core_e44_wide_affine_negative",
        "config": cfg,
        "n_functions_train": len(train_funcs), "n_functions_test": len(test_funcs),
        "n_episodes_train": len(train), "n_episodes_test": len(test),
        "runs": [],
        "reference_e26_tiny": {"mean_test_accuracy": 0.313869992441421, "individual": [0.3095238208770752, 0.30612245202064514, 0.32596370577812195]},
    }
    preds = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        random.seed(seed)
        model = InContextPermutationCore(**cfg)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        gen = torch.Generator().manual_seed(seed)
        for _ in range(2500):
            idx = torch.randint(0, len(train), (128,), generator=gen).tolist()
            c = [train[i] for i in idx]
            bx = torch.tensor([e.tokens for e in c])
            by = torch.tensor([e.target for e in c])
            loss = F.cross_entropy(model(bx), by)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        path = Path("results/hangul_core/e44_wide_affine")
        path.mkdir(parents=True, exist_ok=True)
        model.save(path / f"seed{seed}.pt")
        model.eval()
        with torch.inference_mode():
            logits = model(x)
            train_x = torch.tensor([e.tokens for e in train])
            train_y = torch.tensor([e.target for e in train])
            train_acc = float((model(train_x).argmax(-1) == train_y).float().mean())
        out["runs"].append({
            "seed": seed, "n_parameters": model.n_parameters,
            "train_accuracy": train_acc, "test_accuracy": float((logits.argmax(-1) == y).float().mean()),
        })
        preds.append(logits.argmax(-1))
        print("seed", seed, "train", round(train_acc, 4), "test", round(float((logits.argmax(-1) == y).float().mean()), 4), flush=True)
    out["mean_test_accuracy"] = mean(r["test_accuracy"] for r in out["runs"])
    out["agreement_gate"] = agreement_gate_summary(torch.stack(preds), y)
    path = Path("results/hangul_core/e44_wide_affine/summary.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print("mean", out["mean_test_accuracy"], "baseline", out["reference_e26_tiny"]["mean_test_accuracy"])
    print("gate", {k: v for k, v in out["agreement_gate"]["thresholds"].items()})


if __name__ == "__main__":
    main()
