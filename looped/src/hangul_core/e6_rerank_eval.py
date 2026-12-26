"""E6: verifier-guided beam reranking on E1/E2 main RLT residual errors."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from .box_data import load_box_benchmark
from .box_task import BoxCoreSystem
from .data import load_color_benchmark
from .orchestrator import HangulCoreSystem
from .rerank import evaluate_rerank


def _stats(vals):
    vals = [float(v) for v in vals]
    return {"mean": float(mean(vals)), "sd": float(stdev(vals)) if len(vals) > 1 else None}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--widths", type=int, nargs="+", default=[1, 4, 16, 64, 256])
    p.add_argument("--out-dir", type=Path, default=Path("results/hangul_core/e6_verifier_rerank"))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    color_bm = load_color_benchmark(style="compact", train_per_length=48, eval_per_answer=16)
    box_bm = load_box_benchmark(style="compact", train_per_length=48, eval_per_answer=16)
    result: dict[str, Any] = {
        "protocol": {
            "tasks": ["color_rewrite", "box_move"],
            "splits": "OOD 192 prompts each (length 9,10,12,16 × 48)",
            "candidates": "beam search over product of core per-step log-softmaxes; no transition-table use",
            "selection": "highest-probability candidate passing independent KoreanTraceVerifier; else top1",
            "widths": [int(w) for w in args.widths],
        },
        "color": {}, "box": {},
    }
    for task, bm, systems, out_key in (
        (
            "color_rewrite", color_bm, None, "color",
        ),
        ("box_move", box_bm, None, "box"),
    ):
        for core in ("gru", "rlt"):
            seed_results = {}
            for seed in (0, 1, 2):
                if task == "color_rewrite":
                    ckpt = Path(f"results/hangul_core/e1_modular/{core}_seed{seed}.pt")
                    system = HangulCoreSystem.from_checkpoint(ckpt, device="cpu")
                else:
                    ckpt = Path(f"results/hangul_core/e2_box_modular/{core}_seed{seed}.pt")
                    system = BoxCoreSystem.from_checkpoint(ckpt, device="cpu")
                ev = evaluate_rerank(
                    system, bm.ood_eval, widths=args.widths, task=task
                )
                seed_results[str(seed)] = ev["by_width"]
                print(
                    f"[{task} {core} seed{seed}] "
                    + " ".join(
                        f"W{w}:{ev['by_width'][str(w)]['overall']['verified']:.3f}"
                        for w in args.widths
                    ),
                    flush=True,
                )
            result[out_key][core] = {
                "by_seed": seed_results,
                "aggregate": {
                    str(w): {
                        metric: _stats(
                            seed_results[str(s)][str(w)]["overall"][metric]
                            for s in (0, 1, 2)
                        )
                        for metric in (
                            "top1_thought_exact", "candidate_contains_gold",
                            "thought_exact", "answer_correct", "verified",
                            "reranked_over_top1", "checked_candidates",
                        )
                    }
                    for w in args.widths
                },
            }
    out = args.out_dir / "summary.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {out}")
    for task in ("color", "box"):
        for core in ("gru", "rlt"):
            agg = result[task][core]["aggregate"]
            print(
                task, core,
                "top1 verified", round(agg[str(args.widths[0])]["verified"]["mean"], 4),
                "bestW", args.widths[-1],
                round(agg[str(args.widths[-1])]["verified"]["mean"], 4),
            )


if __name__ == "__main__":
    main()
