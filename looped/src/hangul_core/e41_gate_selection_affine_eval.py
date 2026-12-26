"""E41: validation-based gate threshold selection + agreement gate on E26 affine seeds."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .affine_induction import affine_split, build_affine_episodes
from .ensemble_gate import agreement_gate_summary
from .permutation_induction import InContextPermutationCore


def main() -> None:
    root = Path(".")
    e39_path = root / "results/hangul_core/e39_multisplit_agreement_gate/summary.json"
    e39 = json.loads(e39_path.read_text(encoding="utf-8"))
    discovery = "20261226"
    min_coverage = 0.70
    validation = {
        k: e39["by_split"][discovery]["thresholds"][k] for k in ("1", "2", "3")
    }
    eligible = [
        k for k in ("1", "2", "3")
        if validation[k]["coverage"] >= min_coverage
    ]
    selected = max(
        eligible,
        key=lambda k: validation[k]["accuracy_on_accepted"],
    )
    heldout_splits = ["20261227", "20261228"]
    heldout = [
        e39["by_split"][s]["thresholds"][selected] for s in heldout_splits
    ]
    out = {
        "experiment": "hangul_core_e41_gate_threshold_selection_and_affine_gate",
        "threshold_selection": {
            "discovery_split": discovery,
            "rule": "among thresholds with validation coverage >= 0.70, maximize validation accepted accuracy",
            "validation_thresholds": validation,
            "selected_threshold": selected,
            "heldout_splits": heldout_splits,
            "heldout_mean_coverage": sum(h["coverage"] for h in heldout) / len(heldout),
            "heldout_mean_accuracy_on_accepted": sum(h["accuracy_on_accepted"] for h in heldout) / len(heldout),
            "note": "heldout splits are the same E39 splits not used to discover E37 gate; threshold selection is post-hoc on existing data, not a new independent training run",
        },
    }
    # Affine gate on the saved E26 three seeds.
    _tr, te = affine_split(p=7, train_count=37)
    eps = build_affine_episodes(te, p=7)
    x = torch.tensor([e.tokens for e in eps])
    y = torch.tensor([e.target for e in eps])
    preds, probs = [], []
    for seed in range(3):
        model, _ = InContextPermutationCore.load(
            root / f"results/hangul_core/e26_affine_induction/seed{seed}.pt"
        )
        model.eval()
        with torch.inference_mode():
            logits = model(x)
        preds.append(logits.argmax(-1))
        probs.append(logits.softmax(-1))
    affine_gate = agreement_gate_summary(torch.stack(preds), y)
    out["affine_e26_gate"] = affine_gate
    out["affine_e26_softmax_ensemble_accuracy"] = float(
        (sum(probs).argmax(-1) == y).float().mean()
    )
    path = root / "results/hangul_core/e41_gate_selection_affine/summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps({
        "selected_threshold": selected,
        "heldout_mean_coverage": out["threshold_selection"]["heldout_mean_coverage"],
        "heldout_mean_accuracy": out["threshold_selection"]["heldout_mean_accuracy_on_accepted"],
        "affine_thresholds": affine_gate["thresholds"],
        "affine_all_disagree_n": affine_gate["all_disagree_n"],
        "affine_all_disagree_majority_accuracy": affine_gate["all_disagree_majority_accuracy"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
