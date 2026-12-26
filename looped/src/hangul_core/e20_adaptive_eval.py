"""E20: adaptive test-time reasoning depth on bracket_depth (verify -> widen beam).

For each prompt: verify top-1 trajectory. If it fails, run beam search at
width 4, 16, 64, 256 in order until a verifier-accepted path exists. If none
exists at the largest budget, abstain (do not fabricate an answer).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

import torch
import torch.nn.functional as F

from .bracket_data import load_bracket_benchmark
from .task_registry import system_from_checkpoint


def beam_paths_vectorized(logits: torch.Tensor, width: int) -> list[tuple[int, ...]]:
    lp = F.log_softmax(logits.float(), dim=-1)
    n, s = lp.shape
    width = max(1, min(int(width), s ** n))
    scores = torch.zeros(1)
    paths = torch.zeros((1, 0), dtype=torch.long)
    for t in range(n):
        cand = scores[:, None] + lp[t][None, :]
        vals, idx = torch.topk(cand.flatten(), k=min(width, cand.numel()))
        scores = vals
        prev = idx // s
        state = idx % s
        paths = torch.cat([paths[prev], state[:, None]], dim=1)
    return [tuple(int(v) for v in row) for row in paths.tolist()]


def _core_logits(system, prompt: str):
    parsed = system.knowledge.parse_color_prompt(prompt)
    starts = torch.tensor([parsed.start_state_id], dtype=torch.long)
    ops = torch.tensor([parsed.operation_ids], dtype=torch.long)
    lengths = torch.tensor([parsed.length], dtype=torch.long)
    with torch.inference_mode():
        return parsed, system.core(starts, ops, lengths)[0, : parsed.length].cpu()


def _verify_path(system, prompt: str, parsed, path: tuple[int, ...]) -> bool:
    state_ids = (parsed.start_state_id,) + path
    realized = system.realizer.realize(state_ids)
    return bool(system.verifier.verify(prompt, realized.completion).ok)


def evaluate_checkpoint(ckpt: str, examples, widths=(1, 4, 16, 64, 256)) -> dict[str, Any]:
    _task, system = system_from_checkpoint(ckpt)
    rows = []
    for e in examples:
        parsed, logits = _core_logits(system, e.prompt)
        gold = tuple(system.knowledge.state_id(s) for s in e.state_trace[1:])
        checked = set()
        accepted = None
        accepted_width = None
        accepted_path = None
        num_checks = 0
        for width in widths:
            for path in beam_paths_vectorized(logits, width):
                if path in checked:
                    continue
                checked.add(path)
                num_checks += 1
                if _verify_path(system, e.prompt, parsed, path):
                    accepted = path
                    accepted_width = width
                    accepted_path = path
                    break
            if accepted is not None:
                break
        top1 = beam_paths_vectorized(logits, 1)[0]
        rows.append({
            "length": int(e.length),
            "top1_correct": float(top1 == gold),
            "answered": float(accepted is not None),
            "answered_correct": float(accepted == gold),
            "abstain": float(accepted is None),
            "stop_width": accepted_width,
            "verified_candidates": num_checks,
            "budget_exhausted": float(accepted is None),
        })
    n = len(rows)
    stop_counts = Counter(str(r["stop_width"]) for r in rows if r["stop_width"] is not None)
    return {
        "checkpoint": ckpt,
        "n": n,
        "top1_verified": mean(r["top1_correct"] for r in rows),
        "answered_rate": mean(r["answered"] for r in rows),
        "answered_correct_rate": mean(r["answered_correct"] for r in rows),
        "abstain_rate": mean(r["abstain"] for r in rows),
        "accuracy_on_answered": (sum(r["answered_correct"] for r in rows) / sum(r["answered"] for r in rows)) if any(r["answered"] for r in rows) else None,
        "mean_verified_candidates_per_prompt": mean(r["verified_candidates"] for r in rows),
        "stop_width_counts": dict(stop_counts),
        "by_length": {
            str(L): {
                "n": sum(r["length"] == L for r in rows),
                "top1_verified": mean(r["top1_correct"] for r in rows if r["length"] == L),
                "answered_rate": mean(r["answered"] for r in rows if r["length"] == L),
                "answered_correct_rate": mean(r["answered_correct"] for r in rows if r["length"] == L),
            }
            for L in sorted({r["length"] for r in rows})
        },
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="only seed0 base/wide")
    p.add_argument("--out", type=Path, default=Path("results/hangul_core/e20_adaptive/summary.json"))
    args = p.parse_args()
    bm = load_bracket_benchmark(style="compact")
    examples = bm.ood_eval
    groups = {
        "base": [
            f"results/hangul_core/e12_bracket/{core}_seed{s}.pt"
            for core in ("gru", "rlt") for s in (0, 1, 2)
        ],
        "wide": [
            f"results/hangul_core/e15_core_wide/{core}_seed{s}.pt"
            for core in ("gru", "rlt") for s in (0, 1)
        ],
    }
    if args.quick:
        groups = {
            "base": ["results/hangul_core/e12_bracket/gru_seed0.pt",
                     "results/hangul_core/e12_bracket/rlt_seed0.pt"],
            "wide": ["results/hangul_core/e15_core_wide/gru_seed0.pt",
                     "results/hangul_core/e15_core_wide/rlt_seed0.pt"],
        }
    result = {
        "experiment": "hangul_core_e20_adaptive_test_time_reasoning",
        "widths": [1, 4, 16, 64, 256],
        "policy": "verify top-1; if fails, widen beam 4→16→64→256 until verified; else abstain",
        "n": len(examples),
        "runs": {},
    }
    for group, ckpts in groups.items():
        for ckpt in ckpts:
            ev = evaluate_checkpoint(ckpt, examples)
            result["runs"][f"{group}:{Path(ckpt).stem}"] = {"group": group, **ev}
            print(group, Path(ckpt).stem, "top1", round(ev["top1_verified"], 4),
                  "answered", round(ev["answered_rate"], 4),
                  "correct_answered", round(ev["answered_correct_rate"], 4),
                  "abstain", round(ev["abstain_rate"], 4),
                  "avg_checks", round(ev["mean_verified_candidates_per_prompt"], 2),
                  "stop", ev["stop_width_counts"], flush=True)
    for group in groups:
        vals = [v for v in result["runs"].values() if v["group"] == group]
        result.setdefault("aggregate", {})[group] = {
            "n_checkpoints": len(vals),
            "top1_verified": mean(v["top1_verified"] for v in vals),
            "answered_rate": mean(v["answered_rate"] for v in vals),
            "answered_correct_rate": mean(v["answered_correct_rate"] for v in vals),
            "abstain_rate": mean(v["abstain_rate"] for v in vals),
            "mean_verified_candidates_per_prompt": mean(v["mean_verified_candidates_per_prompt"] for v in vals),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", args.out)
    print(json.dumps(result["aggregate"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
