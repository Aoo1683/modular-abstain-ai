"""E37: seed-consensus gating helpers for function-induction predictions."""
from __future__ import annotations

from typing import Any

import torch


def agreement_gate_summary(predictions: torch.Tensor, targets: torch.Tensor | None = None) -> dict[str, Any]:
    """Summarize how confidence-by-agreement trades coverage for accuracy.

    predictions: int tensor [n_models, n_examples].
    The majority answer is torch.mode; examples with max agreement count >= k
    are accepted for thresholds k.
    """
    pred = torch.as_tensor(predictions, dtype=torch.long)
    if pred.ndim != 2:
        raise ValueError("predictions must be [n_models, n_examples]")
    n_models, n = pred.shape
    majority = torch.mode(pred, dim=0).values
    agree_count = torch.zeros(n, dtype=torch.long)
    for i in range(n):
        agree_count[i] = int(torch.bincount(pred[:, i], minlength=int(pred.max()) + 1).max())
    out: dict[str, Any] = {"n": n, "n_models": n_models, "thresholds": {}}
    for threshold in range(1, n_models + 1):
        accepted = agree_count >= threshold
        entry = {"accepted_n": int(accepted.sum()), "coverage": float(accepted.float().mean())}
        if targets is not None:
            y = torch.as_tensor(targets, dtype=torch.long)
            entry["accuracy_on_accepted"] = (
                float((majority[accepted] == y[accepted]).float().mean()) if accepted.any() else None
            )
        out["thresholds"][str(threshold)] = entry
    if targets is not None:
        y = torch.as_tensor(targets, dtype=torch.long)
        out["all_examples_majority_accuracy"] = float((majority == y).float().mean())
        out["individual_accuracy"] = [float((pred[i] == y).float().mean()) for i in range(n_models)]
        disagree = agree_count == 1
        out["all_disagree_n"] = int(disagree.sum())
        out["all_disagree_majority_accuracy"] = (
            float((majority[disagree] == y[disagree]).float().mean()) if disagree.any() else None
        )
    return out


__all__ = ["agreement_gate_summary"]
