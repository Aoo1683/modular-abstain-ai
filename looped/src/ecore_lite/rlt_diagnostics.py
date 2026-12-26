"""Diagnostic helpers for the RLT-lite recurrence audit.

The functions here do not change the model's default computation. They
summarize the optional trace emitted by ``RLTLite.forward(..., return_diagnostics=True)``
and collect per-parameter gradient norms from a training step.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Optional

import torch

from .permutation_task import PermutationTask


TRACE_KEYS = (
    "gate_mean",
    "gate_var",
    "gate_sat_lo",
    "gate_sat_hi",
    "state_l2",
    "state_cos",
    "attn_entropy",
    "attn_entropy_norm",
    "attn_max",
    "update_to_e_ratio",
)


def summarize_trace(
    raw: dict[str, list[Optional[torch.Tensor]]],
) -> dict[str, Any]:
    """Turn per-step batch vectors into JSON-safe trajectories and aggregates.

    Values are computed over the batch first (mean and population SD), then
    reported per recurrence step. Step 0 has no previous state, so cosine and
    prefix-normalized entropy are null there.
    """
    any_key = next(k for k in TRACE_KEYS if raw.get(k))
    n_steps = len(raw[any_key])
    n_examples = int(raw[any_key][0].numel()) if n_steps else 0
    by_step: dict[str, dict[str, list[Optional[float]]]] = {}
    for key in TRACE_KEYS:
        means: list[Optional[float]] = []
        stds: list[Optional[float]] = []
        for value in raw.get(key, []):
            if value is None:
                means.append(None)
                stds.append(None)
                continue
            values = value.detach().float().cpu()
            means.append(float(values.mean()))
            stds.append(float(values.std(unbiased=False)) if values.numel() > 1 else 0.0)
        by_step[key] = {"mean": means, "std": stds}

    aggregate: dict[str, Optional[float]] = {}
    for key, series in by_step.items():
        valid = [v for v in series["mean"] if v is not None and math.isfinite(v)]
        aggregate[f"{key}_mean_over_steps"] = (
            float(sum(valid) / len(valid)) if valid else None
        )

    def step_series(key: str) -> list[float]:
        return [
            float(v)
            for v in by_step[key]["mean"]
            if v is not None and math.isfinite(v)
        ]

    state_l2 = step_series("state_l2")
    state_cos = step_series("state_cos")
    attn_entropy = step_series("attn_entropy")
    normalized_entropy = step_series("attn_entropy_norm")
    attn_max = step_series("attn_max")
    update_ratio = step_series("update_to_e_ratio")
    aggregate.update(
        {
            "state_l2_first": state_l2[0] if state_l2 else None,
            "state_l2_last": state_l2[-1] if state_l2 else None,
            "state_l2_max": max(state_l2) if state_l2 else None,
            "state_l2_last_over_first": (
                state_l2[-1] / state_l2[0]
                if state_l2 and state_l2[0] > 0
                else None
            ),
            "state_cos_mean": (
                float(sum(state_cos) / len(state_cos)) if state_cos else None
            ),
            "state_cos_last": state_cos[-1] if state_cos else None,
            "state_cos_min": min(state_cos) if state_cos else None,
            "attn_entropy_first": attn_entropy[0] if attn_entropy else None,
            "attn_entropy_last": attn_entropy[-1] if attn_entropy else None,
            "attn_entropy_norm_mean": (
                float(sum(normalized_entropy) / len(normalized_entropy))
                if normalized_entropy
                else None
            ),
            "attn_max_mean": (
                float(sum(attn_max) / len(attn_max)) if attn_max else None
            ),
            "update_to_e_ratio_max": max(update_ratio) if update_ratio else None,
        }
    )
    return {
        "n_steps": n_steps,
        "n_examples": n_examples,
        "by_step": by_step,
        "aggregate": aggregate,
    }


def trace_probe(
    model,
    task: PermutationTask,
    length: int,
    *,
    examples: int = 64,
    seed: int = 777001,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Run a fixed-length, fixed-example diagnostic trace in eval mode."""
    was_training = model.training
    model.eval()
    generator = torch.Generator().manual_seed(seed + 1009 * int(length))
    try:
        with torch.no_grad():
            batch = task.sample(
                examples,
                int(length),
                int(length),
                generator=generator,
                device=device,
            )
            _, _, raw = model(
                batch.tokens, batch.query_pos, return_diagnostics=True
            )
            return summarize_trace(raw)
    finally:
        model.train(was_training)


def _gradient_group(name: str) -> str:
    if name.startswith(("tok_emb", "pos_emb")):
        return "embeddings"
    if name.startswith("enc_blocks"):
        return "encoder"
    if name.startswith("s_star"):
        return "state_init"
    if name.startswith("merge_gate"):
        return "merge_gate"
    if name.startswith("merge_state"):
        return "merge_state"
    if name.startswith("dec_cross"):
        return "cross_attention"
    if name.startswith("dec_ffn"):
        return "decoder_ffn"
    if name.startswith("head"):
        return "head"
    if name.startswith(("state_norm", "dec_norm", "norm_out", "carry_norm")):
        return "normalization"
    return "other"


def gradient_norms(model) -> dict[str, Any]:
    """Per-parameter and grouped L2 gradient norms (call after backward)."""
    groups_sq: dict[str, float] = defaultdict(float)
    params: dict[str, float] = {}
    total_sq = 0.0
    all_finite = True
    for name, parameter in model.named_parameters():
        grad = parameter.grad
        if grad is None:
            continue
        norm_sq = float(grad.detach().float().pow(2).sum().item())
        total_sq += norm_sq
        groups_sq[_gradient_group(name)] += norm_sq
        params[name] = math.sqrt(norm_sq)
        if not math.isfinite(norm_sq):
            all_finite = False
    return {
        "total_l2": math.sqrt(total_sq),
        "all_finite": all_finite,
        "groups_l2": {key: math.sqrt(value) for key, value in groups_sq.items()},
        "parameters_l2": params,
    }


def milestones_from_probes(
    probes: list[dict[str, Any]],
    id_lengths: list[int],
    ood_lengths: list[int],
) -> dict[str, Optional[int] | float]:
    """Find the first probe step satisfying preregistered milestone criteria."""
    first_id_all_100: Optional[int] = None
    first_ood_gt_90: Optional[int] = None
    first_ood_gt_50: Optional[int] = None
    max_id_min: float = -1.0
    max_ood: float = -1.0
    for probe in probes:
        if "accuracy_by_length" not in probe:
            continue
        acc = probe["accuracy_by_length"]
        id_values = [acc[str(length)] for length in id_lengths]
        ood_values = [acc[str(length)] for length in ood_lengths]
        max_id_min = max(max_id_min, min(id_values))
        ood_mean = sum(ood_values) / len(ood_values)
        max_ood = max(max_ood, ood_mean)
        if first_id_all_100 is None and min(id_values) >= 1.0:
            first_id_all_100 = int(probe["step"])
        if first_ood_gt_90 is None and ood_mean > 0.9:
            first_ood_gt_90 = int(probe["step"])
        if first_ood_gt_50 is None and ood_mean > 0.5:
            first_ood_gt_50 = int(probe["step"])
    return {
        "first_id_all_100_step": first_id_all_100,
        "first_ood_mean_gt_90_step": first_ood_gt_90,
        "first_ood_mean_gt_50_step": first_ood_gt_50,
        "max_probe_id_min": max_id_min,
        "max_probe_ood_mean": max_ood,
    }
