"""Aggregate E8 branch learned-parser seeds, stress, and counterfactual results."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, stdev


ROOT = Path("results/hangul_core")
SEEDS = [(0, "e8_branch_parser_seed0"), (1, "e8_branch_parser_seed1"), (2, "e8_branch_parser_seed2")]


def _stats(vals):
    vals = [float(v) for v in vals]
    return {"mean": mean(vals), "sd": stdev(vals) if len(vals) > 1 else None, "min": min(vals), "max": max(vals)}


def main() -> None:
    summaries = {
        str(seed): json.loads((ROOT / dirname / "summary.json").read_text(encoding="utf-8"))
        for seed, dirname in SEEDS
    }
    out = {"seeds": list(summaries), "complete_prompt_parse": {}, "stress": {}, "integration_ood": {}, "counterfactual": {}}
    for style in ("natural", "compact"):
        out["complete_prompt_parse"][style] = _stats(s["complete_prompt_parse"][style]["complete_all"] for s in summaries.values())
    for head in ("branch_ops", "branch_start"):
        out["stress"][head] = {
            "by_seed": {seed: s["stress"][head]["accuracy"] for seed, s in summaries.items()},
            **_stats(s["stress"][head]["accuracy"] for s in summaries.values()),
        }
    keys = sorted(next(iter(summaries.values()))["integration_ood"])
    for key in keys:
        out["integration_ood"][key] = _stats(s["integration_ood"][key]["overall"]["verified_rate"] for s in summaries.values())
    for core in ("gru", "rlt"):
        out["counterfactual"][core] = {
            "n_pairs": summaries["0"]["condition_counterfactual"][core]["n_pairs"],
            "gold_differs_pairs": summaries["0"]["condition_counterfactual"][core]["gold_differs_pairs"],
            "both_verified_rate": _stats(s["condition_counterfactual"][core]["both_verified_rate"] for s in summaries.values()),
            "sensitivity_when_gold_differs": _stats(s["condition_counterfactual"][core]["counterfactual_sensitivity_when_gold_differs"] for s in summaries.values()),
        }
    out["parameters"] = {
        "branch_heads": summaries["0"]["trained_branch_head_parameters"],
        "full_parser_file": summaries["0"]["total_parser_parameters"],
    }
    path = ROOT / "e8_branch_parser_aggregate.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print("parse", {k: v["mean"] for k, v in out["complete_prompt_parse"].items()})
    print("stress", {k: v["by_seed"] for k, v in out["stress"].items()})
    print("integration means", sorted(set(round(v["mean"], 4) for v in out["integration_ood"].values())))
    print("counterfactual", out["counterfactual"])


if __name__ == "__main__":
    main()
