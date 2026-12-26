"""Aggregate the colour-rewrite Korean RLT-lite vs matched-FFN pilot."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable


ARCH_PATTERNS = {
    "rlt_init05": "rlt_init05_seed*.json",
    "ffn_d2ff176": "ffn_d2ff176_seed*.json",
}


def _stats(values: Iterable[float]) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    return {
        "n": len(vals),
        "mean": mean(vals),
        "sd": stdev(vals) if len(vals) > 1 else None,
        "min": min(vals),
        "max": max(vals),
    }


def _pick(d: dict[str, Any], path: list[str]):
    cur: Any = d
    for key in path:
        if cur is None:
            return None
        cur = cur.get(key)
    return cur


def _row(d: dict[str, Any]) -> dict[str, Any]:
    ev = d["evaluation"]
    row = {
        "seed": int(d["config"]["seed"]),
        "n_parameters": int(d["n_parameters"]),
        "vocab_size": int(d["vocab_size"]),
        "time_train_s": d["timing"]["train_s"],
        "time_total_s": d["timing"]["total_s"],
    }
    for split in ("id", "ood"):
        for key, path in {
            "answer_accuracy": ["teacher_forced", split, "overall", "answer_accuracy"],
            "token_accuracy": ["teacher_forced", split, "overall", "token_accuracy"],
            "format_rate": ["teacher_forced", split, "overall", "format_rate"],
            "thought_exact_accuracy": [
                "teacher_forced", split, "overall", "thought_exact_accuracy"
            ],
            "completion_exact_accuracy": [
                "teacher_forced", split, "overall", "completion_exact_accuracy"
            ],
            "answer_token_exact_accuracy": [
                "teacher_forced", split, "overall", "answer_token_exact_accuracy"
            ],
        }.items():
            row[f"{split}_tf_{key}"] = _pick(ev, path)
        for key, path in {
            "answer_accuracy": ["free_generation", split, "overall", "answer_accuracy"],
            "full_accuracy": ["free_generation", split, "overall", "full_accuracy"],
            "format_rate": ["free_generation", split, "overall", "format_rate"],
            "thought_exact_accuracy": [
                "free_generation", split, "overall", "thought_exact_accuracy"
            ],
        }.items():
            row[f"{split}_free_{key}"] = _pick(ev, path)
    return row


def _by_length(d: dict[str, Any], split: str, source: str, metric: str) -> dict[str, float]:
    table = d["evaluation"][source][split]
    if not table:
        return {}
    return {
        length: float(values[metric])
        for length, values in table["by_length"].items()
        if metric in values
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--root", type=Path, default=Path("results/rlt_ko_pilot/color_bpe")
    )
    p.add_argument(
        "--out", type=Path, default=Path("results/rlt_ko_pilot/summary.json")
    )
    args = p.parse_args()
    result: dict[str, Any] = {"architectures": {}, "protocol": {}}
    all_rows = []
    for arch, pattern in ARCH_PATTERNS.items():
        files = sorted(args.root.glob(pattern))
        docs = []
        for f in files:
            if f.name.endswith(".tokenizer.json"):
                continue
            doc = json.loads(f.read_text(encoding="utf-8"))
            if "evaluation" in doc and "config" in doc:
                docs.append(doc)
        rows = sorted((_row(d) for d in docs), key=lambda r: r["seed"])
        if not rows:
            result["architectures"][arch] = {"n": 0}
            continue
        numeric_keys = [
            k
            for k in rows[0]
            if k not in ("seed", "n_parameters", "vocab_size")
        ]
        aggregate = {key: _stats(row[key] for row in rows) for key in numeric_keys}
        by_length = {"id": {}, "ood": {}}
        for split in ("id", "ood"):
            lengths = sorted(
                set().union(
                    *[
                        _by_length(d, split, source, metric).keys()
                        for d in docs
                        for source in ("teacher_forced", "free_generation")
                        for metric in ("answer_accuracy", "full_accuracy")
                        if d["evaluation"][source][split]
                    ]
                ),
                key=lambda x: int(x),
            )
            for length in lengths:
                item: dict[str, Any] = {"length": int(length)}
                for source in ("teacher_forced", "free_generation"):
                    metrics: set[str] = set()
                    for d in docs:
                        table = d["evaluation"][source][split]
                        if table and length in table["by_length"]:
                            metrics.update(
                                key
                                for key, value in table["by_length"][length].items()
                                if key != "n" and isinstance(value, (int, float))
                            )
                    for metric in sorted(metrics):
                        vals = []
                        for d in docs:
                            table = _by_length(d, split, source, metric)
                            if length in table:
                                vals.append(table[length])
                        if vals:
                            item[f"{source}_{metric}"] = _stats(vals)
                by_length[split][length] = item
        first = docs[0]
        result["architectures"][arch] = {
            "n": len(docs),
            "seeds": [r["seed"] for r in rows],
            "n_parameters": rows[0]["n_parameters"],
            "vocab_size": rows[0]["vocab_size"],
            "config": {
                k: first["config"].get(k)
                for k in (
                    "arch", "benchmark", "tokenizer", "prompt_style", "d_model",
                    "d_ff", "ffn_depth", "max_pos", "steps", "batch_size", "lr",
                    "weight_decay", "warmup_frac", "init_scale", "gate_bias_init",
                    "state_norm_mode", "bpe_vocab_size", "data_seed",
                )
            },
            "aggregate": aggregate,
            "by_seed": rows,
            "by_length": by_length,
        }
        for row in rows:
            all_rows.append({"arch": arch, **row})
        result["protocol"] = {
            "step_count": 1500,
            "batch_size": 64,
            "seeds": [0, 1, 2],
            "id_lengths": list(range(1, 9)),
            "ood_lengths": [9, 10, 12, 16],
            "chance_answer_accuracy": 1.0 / 3.0,
            "train_examples": first["data"]["splits"]["train"]["n"],
            "id_examples": first["data"]["splits"]["id_eval"]["n"],
            "ood_examples": first["data"]["splits"]["ood_eval"]["n"],
            "generation_examples_per_length": first["config"]["gen_examples_per_length"],
            "train_id_prompt_overlap": first["data"]["prompt_overlap"]["train_id"],
            "train_ood_prompt_overlap": first["data"]["prompt_overlap"]["train_ood"],
            "note": (
                "Equal parameter count to within 0.08%, same data/tokenizer/steps/batch/decoding. "
                "RLT-lite is sequential over tokens and far slower per training step; not FLOP-matched."
            ),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if all_rows:
        keys = list(all_rows[0])
        with args.out.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            writer.writerows(all_rows)
    print(f"WROTE {args.out}")
    for arch, a in result["architectures"].items():
        if not a.get("n"):
            continue
        agg = a["aggregate"]
        print(
            arch,
            "n=", a["n"],
            "params=", a["n_parameters"],
            "ID_free_answer=", round(agg["id_free_answer_accuracy"]["mean"], 4),
            "ID_free_full=", round(agg["id_free_full_accuracy"]["mean"], 4),
            "OOD_free_answer=", round(agg["ood_free_answer_accuracy"]["mean"], 4),
            "OOD_free_full=", round(agg["ood_free_full_accuracy"]["mean"], 4),
            "OOD_tf_token=", round(agg["ood_tf_token_accuracy"]["mean"], 4),
            "train_s=", round(agg["time_train_s"]["mean"], 2),
        )


if __name__ == "__main__":
    main()
