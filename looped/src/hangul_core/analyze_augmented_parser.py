"""Aggregate E10 augmented learned-parser seeds and compare to E5/E8 stress."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, stdev


ROOT = Path("results/hangul_core")
SEEDS = [(0, "e10_augmented_parser_seed0"), (1, "e10_augmented_parser_seed1"), (2, "e10_augmented_parser_seed2")]


def _stats(vals):
    vals = [float(v) for v in vals]
    return {
        "mean": float(mean(vals)),
        "sd": float(stdev(vals)) if len(vals) > 1 else None,
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def main() -> None:
    sums = {str(seed): json.loads((ROOT / dir / "summary.json").read_text(encoding="utf-8")) for seed, dir in SEEDS}
    out = {
        "seeds": list(sums),
        "parser_parameters": sums["0"]["parser_parameters"],
        "vocab_size": sums["0"]["vocab_size"],
        "augmentation_pairs": sums["0"]["augmentation_pairs"],
    }
    out["stress"] = {}
    e5 = json.loads((ROOT / "e5_learned_parser_aggregate.json").read_text(encoding="utf-8"))
    e8 = json.loads((ROOT / "e8_branch_parser_aggregate.json").read_text(encoding="utf-8"))
    baselines = {**{k: v["mean"] for k, v in e5["stress"].items()},
                 "branch_ops": e8["stress"]["branch_ops"]["mean"],
                 "branch_start": e8["stress"]["branch_start"]["mean"]}
    for head in sorted(sums["0"]["stress"]):
        vals = {seed: s["stress"][head]["accuracy"] for seed, s in sums.items()}
        out["stress"][head] = {
            "n": sums["0"]["stress"][head]["n"],
            "by_seed": vals,
            **_stats(vals.values()),
            "baseline_mean": baselines.get(head),
            "delta_vs_baseline": float(mean(vals.values()) - baselines[head]) if head in baselines else None,
        }
    out["complete_prompt_parse"] = {
        key: _stats(s["complete_prompt_parse"][key].get("all", s["complete_prompt_parse"][key].get("complete_all", 0)) for s in sums.values())
        for key in sorted(sums["0"]["complete_prompt_parse"])
    }
    out["integration_ood_gru_seed0"] = {
        key: _stats(s["integration_ood_gru_seed0"][key]["overall"]["verified_rate"] for s in sums.values())
        for key in sorted(sums["0"]["integration_ood_gru_seed0"])
    }
    path = ROOT / "e10_augmented_parser_aggregate.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    for head, v in out["stress"].items():
        print(head, "baseline", None if v["baseline_mean"] is None else round(v["baseline_mean"], 3),
              "aug", round(v["mean"], 3), "by_seed", {k: round(x, 3) for k, x in v["by_seed"].items()})
    print("parse all", {k: round(v["mean"], 3) for k, v in out["complete_prompt_parse"].items()})
    print("integration all", sorted(set(round(v["mean"], 3) for v in out["integration_ood_gru_seed0"].values())))


if __name__ == "__main__":
    main()
