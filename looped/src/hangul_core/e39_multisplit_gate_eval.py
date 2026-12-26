"""E39: multi-split replication of the D7 seed-agreement gate."""
from __future__ import annotations

import json
import random
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

from .dihedral_induction import build_dihedral_episodes, dihedral_split
from .ensemble_gate import agreement_gate_summary
from .permutation_induction import InContextPermutationCore


def main() -> None:
    torch.set_num_threads(1)
    split_seeds = [20261226, 20261227, 20261228]
    out = {
        "experiment": "hangul_core_e39_multisplit_seed_agreement_gate",
        "setup": "D7 train10/test4; 3 split seeds from E30; each split trains model seeds 0-2 for 1500 steps (dropout0); agreement gate is evaluated after training with all seeds' predictions.",
        "by_split": {},
    }
    for split_seed in split_seeds:
        train_funcs, test_funcs = dihedral_split(p=7, train_count=10, seed=split_seed)
        train = build_dihedral_episodes(train_funcs, p=7)
        test = build_dihedral_episodes(test_funcs, p=7)
        x = torch.tensor([e.tokens for e in test])
        y = torch.tensor([e.target for e in test])
        preds = []
        probs = []
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            random.seed(seed)
            model = InContextPermutationCore(n_states=7, max_pos=5)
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
            model.eval()
            with torch.inference_mode():
                logits = model(x)
            preds.append(logits.argmax(-1))
            probs.append(logits.softmax(-1))
        preds_t = torch.stack(preds)
        row = agreement_gate_summary(preds_t, y)
        row["softmax_ensemble_accuracy"] = float((sum(probs).argmax(-1) == y).float().mean())
        row["split_seed"] = split_seed
        row["test_functions"] = [list(f) for f in test_funcs]
        out["by_split"][str(split_seed)] = row
        print("split", split_seed, json.dumps({
            "individual": row["individual_accuracy"],
            "softmax": row["softmax_ensemble_accuracy"],
            "thresholds": row["thresholds"],
            "all_disagree_n": row["all_disagree_n"],
        }, ensure_ascii=False), flush=True)
    agg = {}
    for k in ("1", "2", "3"):
        cov = [r["thresholds"][k]["coverage"] for r in out["by_split"].values()]
        acc = [r["thresholds"][k]["accuracy_on_accepted"] for r in out["by_split"].values()]
        agg[k] = {
            "mean_coverage": mean(cov), "coverage_range": [min(cov), max(cov)],
            "mean_accuracy_on_accepted": mean(acc), "accuracy_range": [min(acc), max(acc)],
        }
    out["aggregate"] = {
        **agg,
        "mean_individual_accuracy": mean(
            mean(r["individual_accuracy"]) for r in out["by_split"].values()
        ),
        "mean_softmax_ensemble_accuracy": mean(
            r["softmax_ensemble_accuracy"] for r in out["by_split"].values()
        ),
        "mean_all_disagree_fraction": mean(
            r["all_disagree_n"] / r["n"] for r in out["by_split"].values()
        ),
    }
    path = Path("results/hangul_core/e39_multisplit_agreement_gate/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps(out["aggregate"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
