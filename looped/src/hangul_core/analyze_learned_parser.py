"""Aggregate E5 learned Korean parser seeds and stress results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable


def _stats(vals: Iterable[float]) -> dict[str, Any]:
    vals = [float(v) for v in vals]
    return {
        "n": len(vals),
        "mean": float(mean(vals)),
        "sd": float(stdev(vals)) if len(vals) > 1 else None,
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/hangul_core"))
    args = parser.parse_args()
    seeds = {}
    for seed, dirname in ((0, "e5_learned_parser"), (1, "e5_learned_parser_seed1"), (2, "e5_learned_parser_seed2")):
        p = args.root / dirname / "summary.json"
        if p.exists():
            seeds[str(seed)] = json.loads(p.read_text(encoding="utf-8"))
    out: dict[str, Any] = {"seeds": {k: {"n_parameters": v["n_parameters_parser"]} for k, v in seeds.items()}}
    # Complete parse on standard benchmark prompts.
    out["complete_prompt_parse"] = {}
    keys = sorted(next(iter(seeds.values()))["complete_prompt_parse_eval"])
    for key in keys:
        out["complete_prompt_parse"][key] = _stats(
            s["complete_prompt_parse_eval"][key]["all"] for s in seeds.values()
        )
    out["stress"] = {}
    stress_keys = sorted(next(iter(seeds.values()))["paraphrase_stress"])
    for key in stress_keys:
        out["stress"][key] = _stats(s["paraphrase_stress"][key]["accuracy"] for s in seeds.values())
        out["stress"][key]["by_seed"] = {
            seed: s["paraphrase_stress"][key]["accuracy"] for seed, s in seeds.items()
        }
    out["integration_ood"] = {}
    ikeys = sorted(next(iter(seeds.values()))["integration_ood"])
    for key in ikeys:
        out["integration_ood"][key] = _stats(
            s["integration_ood"][key]["overall"]["verified_rate"] for s in seeds.values()
        )
    out["training_elapsed_s"] = _stats(
        sum(v["elapsed_s"] for v in s["training"].values()) for s in seeds.values()
    )
    path = args.root / "e5_learned_parser_aggregate.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {path}")
    print("complete parse means", {k: round(v["mean"], 3) for k, v in out["complete_prompt_parse"].items()})
    print("stress", {k: round(v["mean"], 3) for k, v in out["stress"].items()})
    print("integration", {k: round(v["mean"], 3) for k, v in out["integration_ood"].items()})


if __name__ == "__main__":
    main()
