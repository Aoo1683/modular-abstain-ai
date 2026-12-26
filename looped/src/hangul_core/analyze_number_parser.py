"""Aggregate E11 number learned-parser seeds."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, stdev


ROOT = Path("results/hangul_core")
SEEDS = [(0, "e11_number_parser_seed0"), (1, "e11_number_parser_seed1"), (2, "e11_number_parser_seed2")]


def main() -> None:
    sums = {str(seed): json.loads((ROOT / dir / "summary.json").read_text(encoding="utf-8")) for seed, dir in SEEDS}
    out = {"seeds": list(sums), "trained_number_head_parameters": sums["0"]["trained_number_head_parameters"],
           "total_parser_parameters": sums["0"]["total_parser_parameters"], "vocab_size": sums["0"]["vocab_size"]}
    out["complete_prompt_parse"] = {}
    for style in ("natural", "compact"):
        vals = [s["complete_prompt_parse"][style]["all"] for s in sums.values()]
        out["complete_prompt_parse"][style] = {"mean": mean(vals), "min": min(vals), "max": max(vals), "by_seed": {k: s["complete_prompt_parse"][style]["all"] for k, s in sums.items()}}
    out["integration_ood"] = {}
    for key in sorted(sums["0"]["integration_ood"]):
        vals = [s["integration_ood"][key]["overall"]["verified_rate"] for s in sums.values()]
        out["integration_ood"][key] = {"mean": mean(vals), "min": min(vals), "max": max(vals)}
    path = ROOT / "e11_number_parser_aggregate.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print("parse", {k: round(v["mean"], 3) for k, v in out["complete_prompt_parse"].items()})
    print("integration", {k: round(v["mean"], 3) for k, v in out["integration_ood"].items()})


if __name__ == "__main__":
    main()
