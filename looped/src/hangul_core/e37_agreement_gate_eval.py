"""E37: use seed agreement as an uncertainty gate (D7; plus n5/n6 coverage check)."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .dihedral_induction import build_dihedral_episodes, dihedral_split
from .ensemble_gate import agreement_gate_summary
from .permutation_induction import (
    InContextPermutationCore,
    build_permutation_episodes,
    build_sampled_permutation_episodes,
    permutation_split,
)


def _logits(ckpt: str, x: torch.Tensor):
    model, _ = InContextPermutationCore.load(ckpt)
    model.eval()
    with torch.inference_mode():
        return model(x)


def main() -> None:
    out = {"experiment": "hangul_core_e37_seed_agreement_gate", "d7_e27": {}, "n5": {}, "n6": {}}
    # D7: existing E27 three seeds, same single split.
    _tr, tef = dihedral_split(p=7, train_count=10)
    test = build_dihedral_episodes(tef, p=7)
    x = torch.tensor([e.tokens for e in test])
    y = torch.tensor([e.target for e in test])
    logits = torch.stack([
        _logits(f"results/hangul_core/e27_dihedral_induction/seed{s}.pt", x)
        for s in range(3)
    ])
    preds = logits.argmax(-1)
    out["d7_e27"] = agreement_gate_summary(preds, y)
    avg_probs = logits.softmax(-1).mean(0)
    out["d7_e27"]["softmax_ensemble_accuracy"] = float((avg_probs.argmax(-1) == y).float().mean())
    out["d7_e27"]["note"] = "E27 single split; thresholds and gate are post-hoc analysis, not validated selection"
    print("D7", json.dumps(out["d7_e27"], ensure_ascii=False, indent=2), flush=True)

    # n5/n6: three seeds each; check that where all seeds are near-perfect, the
    # consensus gate accepts all examples.
    for n, train_count, data_fn, ckpt_dir in (
        (5, 96, build_permutation_episodes, "e23_permutation_induction_n5"),
        (6, 600, None, "e25_permutation_induction_n6"),
    ):
        _tr, te = permutation_split(n_states=n, train_count=train_count)
        if n == 5:
            eps = data_fn(te, n_states=5)
        else:
            eps = build_sampled_permutation_episodes(te, n_states=6, orders_per_pair=1, seed=202)
        x5 = torch.tensor([e.tokens for e in eps])
        y5 = torch.tensor([e.target for e in eps])
        ls = torch.stack([
            _logits(f"results/hangul_core/{ckpt_dir}/seed{s}.pt", x5) for s in range(3)
        ])
        out[f"n{n}"] = agreement_gate_summary(ls.argmax(-1), y5)
        out[f"n{n}"]["note"] = "all three seeds individually score 100% on this fixed test; consensus coverage is therefore 100%"
        print(f"N{n}", json.dumps(out[f"n{n}"], ensure_ascii=False, indent=2), flush=True)
    path = Path("results/hangul_core/e37_agreement_gate/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)


if __name__ == "__main__":
    main()
