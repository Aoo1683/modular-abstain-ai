"""E42: wider 2-layer D7 core (d_model128, 8 heads, FFN256) — scale probe."""
from __future__ import annotations

import json
import random
from pathlib import Path
from statistics import mean, pstdev

import torch
import torch.nn.functional as F

from .dihedral_induction import build_dihedral_episodes, dihedral_split
from .ensemble_gate import agreement_gate_summary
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
    x = torch.tensor([e.tokens for e in test])
    y = torch.tensor([e.target for e in test])
    cfg = dict(n_states=7, max_pos=5, d_model=128, n_heads=8, d_ff=256, n_layers=2)
    out = {
        "experiment": "hangul_core_e42_wide_d7_scale",
        "config": cfg,
        "split_seed": 20261226,
        "runs": [],
        "reference_base_1500": {
            "mean_test_accuracy": 0.6187641723356009,
            "individual": [0.8928571343421936, 0.38435372710227966, 0.579081654548645],
            "source": "E30 split 20261226 at 1500 steps",
        },
        "reference_e27_2500": {"mean_test_accuracy": 0.6309523809523809},
    }
    preds = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        random.seed(seed)
        model = InContextPermutationCore(**cfg)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        gen = torch.Generator().manual_seed(seed)
        for _ in range(1500):
            idx = torch.randint(0, len(train), (128,), generator=gen).tolist()
            c = [train[i] for i in idx]
            bx = torch.tensor([e.tokens for e in c])
            by = torch.tensor([e.target for e in c])
            loss = F.cross_entropy(model(bx), by)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        path = Path("results/hangul_core/e42_wide_d7")
        path.mkdir(parents=True, exist_ok=True)
        model.save(path / f"seed{seed}.pt")
        model.eval()
        with torch.inference_mode():
            preds.append(model(x).argmax(-1))
        row = {
            "seed": seed, "n_parameters": model.n_parameters,
            "train_accuracy": _acc(model, train), "test_accuracy": _acc(model, test),
        }
        out["runs"].append(row)
        print("seed", seed, round(row["test_accuracy"], 4), flush=True)
    accs = [r["test_accuracy"] for r in out["runs"]]
    out["summary"] = {
        "mean_test_accuracy": mean(accs),
        "std_test_accuracy": pstdev(accs),
        "min_test_accuracy": min(accs), "max_test_accuracy": max(accs),
        "n_parameters": out["runs"][0]["n_parameters"],
        "delta_vs_base_1500_mean_pp": (mean(accs) - out["reference_base_1500"]["mean_test_accuracy"]) * 100,
    }
    out["agreement_gate"] = agreement_gate_summary(torch.stack(preds), y)
    summary_path = Path("results/hangul_core/e42_wide_d7/summary.json")
    summary_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", summary_path)
    print(json.dumps({k: out["summary"][k] for k in (
        "mean_test_accuracy", "std_test_accuracy", "min_test_accuracy",
        "max_test_accuracy", "n_parameters", "delta_vs_base_1500_mean_pp",
    )}, ensure_ascii=False, indent=2))
    print("gate", json.dumps(out["agreement_gate"]["thresholds"], ensure_ascii=False))


if __name__ == "__main__":
    main()
