"""Aggregate E14 dialogue-intent classifier seeds (initial and augmented)."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, stdev

import torch

from .dialogue_intents import INTENT_LABELS


ROOT = Path("results/hangul_core")


def _stats(vals):
    vals = [float(v) for v in vals]
    return {"mean": mean(vals), "sd": stdev(vals) if len(vals) > 1 else None, "min": min(vals), "max": max(vals)}


def _load(pattern):
    return [json.loads((ROOT / pattern.format(s) / "summary.json").read_text(encoding="utf-8")) for s in (0, 1, 2)]


def main() -> None:
    base = _load("e14_intent_classifier_seed{}")
    aug = _load("e14_intent_classifier_aug_seed{}")
    payload = torch.load(ROOT / "e14_intent_classifier_aug_seed0" / "classifier.pt", map_location="cpu", weights_only=False)
    n_params = int(sum(v.numel() for v in payload["state_dict"].values()))
    out = {
        "n_initial_train": base[0]["n_train"],
        "n_augmented_train": aug[0]["n_train"],
        "n_held_out": aug[0]["n_held_out"],
        "n_probe": aug[0]["probe_n"],
        "vocab_size": aug[0]["vocab_size"],
        "classifier_parameters": n_params,
        "initial_held_out_accuracy": _stats(d["held_out_accuracy"] for d in base),
        "augmented_held_out_accuracy": _stats(d["held_out_accuracy"] for d in aug),
        "augmented_probe_accuracy": _stats(d["probe_accuracy"] for d in aug),
        "keyword_baseline_accuracy": aug[0]["keyword_baseline_accuracy"],
        "keyword_baseline_coverage": aug[0]["keyword_coverage"] if "keyword_coverage" in aug[0] else aug[0]["rule_coverage"],
        "augmented_by_seed": {
            str(s): {
                "held_out": d["held_out_accuracy"], "probe": d["probe_accuracy"],
                "train_accuracy": d["training"]["train_accuracy"],
            }
            for s, d in enumerate(aug)
        },
        "per_label_recall_mean": {
            label: _stats(d["per_label"][label]["recall"] for d in aug)["mean"]
            for label in INTENT_LABELS
        },
        "integration_probe": json.loads((ROOT / "e14_intent_integration.json").read_text(encoding="utf-8")),
        "integration_e13_checks": json.loads((ROOT / "e13_dialogue_with_intent" / "summary.json").read_text(encoding="utf-8"))["n_passed"],
        "base_e13_checks": json.loads((ROOT / "e13_dialogue" / "summary.json").read_text(encoding="utf-8"))["n_passed"],
    }
    path = ROOT / "e14_intent_classifier_aggregate.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print("initial held", round(out["initial_held_out_accuracy"]["mean"], 4), "aug held", round(out["augmented_held_out_accuracy"]["mean"], 4), "probe", round(out["augmented_probe_accuracy"]["mean"], 4), "rule", round(out["keyword_baseline_accuracy"], 4))
    print("params", n_params, "integration", out["integration_probe"]["rules_only_passed"], out["integration_probe"]["with_learned_passed"])


if __name__ == "__main__":
    main()
