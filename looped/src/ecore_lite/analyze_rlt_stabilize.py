"""Aggregate the RLT-lite stabilization audit without touching old results."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any, Iterable, Optional

import numpy as np


OLD_SUCCESS_SEEDS = (2, 8, 9)
OLD_FAILURE_SEEDS = (0, 5, 6, 7)
ALL_SEEDS = tuple(range(10))
TRACE_METRICS = (
    "gate_mean_mean_over_steps",
    "gate_var_mean_over_steps",
    "gate_sat_lo_mean_over_steps",
    "gate_sat_hi_mean_over_steps",
    "state_l2_first",
    "state_l2_last",
    "state_l2_max",
    "state_cos_mean",
    "state_cos_last",
    "state_cos_min",
    "attn_entropy_mean_over_steps",
    "attn_entropy_norm_mean",
    "attn_max_mean",
    "update_to_e_ratio_mean_over_steps",
)
GRAD_GROUPS = (
    "merge_gate",
    "merge_state",
    "cross_attention",
    "encoder",
    "decoder_ffn",
    "embeddings",
    "head",
)


def _sd(values: list[float]) -> Optional[float]:
    return float(stdev(values)) if len(values) > 1 else None


def _stats(values: Iterable[float]) -> dict[str, Optional[float] | int]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"n": 0, "mean": None, "sd": None, "median": None, "min": None, "max": None}
    return {
        "n": len(vals),
        "mean": float(mean(vals)),
        "sd": _sd(vals),
        "median": float(median(vals)),
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def load_runs(folder: Path) -> list[dict[str, Any]]:
    runs = []
    if not folder.exists():
        return runs
    for path in sorted(folder.glob("*.json")):
        lower = path.name.lower()
        if any(word in lower for word in ("summary", "analysis", "condition", "smoke")):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "config" in data and "accuracy_by_length" in data and "diagnostics" in data:
            data["_path"] = str(path)
            runs.append(data)
    return runs


def run_record(data: dict[str, Any], old_ood: Optional[float] = None) -> dict[str, Any]:
    c = data["config"]
    diag = data.get("diagnostics", {})
    milestones = diag.get("milestones", {})
    accs = data["accuracy_by_length"]
    train_max = int(c.get("train_max", 8))
    id_values = [v for k, v in accs.items() if int(k) <= train_max]
    ood_values = [v for k, v in accs.items() if int(k) > train_max]
    final_ood = float(data.get("ood_mean_accuracy", sum(ood_values) / len(ood_values)))
    return {
        "seed": int(c["seed"]),
        "final_ood": final_ood,
        "final_id_mean": float(data.get("in_distribution_mean_accuracy", mean(id_values))),
        "success_ood_gt_90": bool(final_ood > 0.90),
        "old_ood": old_ood,
        "first_id_all_100_step": milestones.get("first_id_all_100_step"),
        "first_ood_mean_gt_50_step": milestones.get("first_ood_mean_gt_50_step"),
        "first_ood_mean_gt_90_step": milestones.get("first_ood_mean_gt_90_step"),
        "max_probe_ood_mean": milestones.get("max_probe_ood_mean"),
        "max_probe_id_min": milestones.get("max_probe_id_min"),
        "train_elapsed_s": data.get("train_elapsed_s"),
        "total_s": data.get("timing", {}).get("total_s"),
        "accuracy_by_length": accs,
    }


def accuracy_at_step(data: dict[str, Any], step: int) -> Optional[dict[str, Any]]:
    for cp in data.get("diagnostics", {}).get("checkpoints", []):
        if int(cp["step"]) == int(step) and "accuracy_by_length" in cp:
            return cp
    return None


def trace_aggregate(data: dict[str, Any], step: int, length: int) -> Optional[dict[str, Any]]:
    for cp in data.get("diagnostics", {}).get("checkpoints", []):
        if int(cp["step"]) == int(step):
            trace = cp.get("traces", {}).get(str(length))
            if trace is not None:
                return trace["aggregate"]
    return None


def grad_at_step(data: dict[str, Any], step: int) -> Optional[dict[str, Any]]:
    for snap in data.get("diagnostics", {}).get("train_trace_snapshots", []):
        if int(snap["step"]) == int(step):
            return snap.get("grad_norms")
    return None


def make_group_tables(
    runs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    by_seed = {int(r["config"]["seed"]): r for r in runs}
    groups = {
        "old_success_2_8_9": [s for s in OLD_SUCCESS_SEEDS if s in by_seed],
        "old_failure_0_5_6_7": [s for s in OLD_FAILURE_SEEDS if s in by_seed],
        "old_other_failure_1_3_4": [s for s in (1, 3, 4) if s in by_seed],
        "all_10": [s for s in ALL_SEEDS if s in by_seed],
    }
    sample = next(iter(by_seed.values()), None)
    if sample is None:
        return [], [], []
    probe_steps = sample["diagnostics"]["protocol"]["probe_steps"]
    trace_steps = sample["diagnostics"]["protocol"]["trace_steps"]
    lengths = sample["diagnostics"]["protocol"]["trace_lengths"]

    acc_rows = []
    for step in probe_steps:
        for group, seeds in groups.items():
            ids, oods, mins = [], [], []
            for seed in seeds:
                cp = accuracy_at_step(by_seed[seed], step)
                if cp:
                    ids.append(cp["id_mean_accuracy"])
                    oods.append(cp["ood_mean_accuracy"])
                    mins.append(cp["id_min_accuracy"])
            if ids:
                acc_rows.append(
                    {
                        "group": group,
                        "step": int(step),
                        "n_seeds": len(ids),
                        "id_mean": mean(ids),
                        "id_min_mean": mean(mins),
                        "ood_mean": mean(oods),
                        "ood_seed_values": [round(v, 6) for v in oods],
                    }
                )

    trace_rows = []
    for step in trace_steps:
        for length in lengths:
            for group, seeds in groups.items():
                aggregates = []
                for seed in seeds:
                    agg = trace_aggregate(by_seed[seed], step, int(length))
                    if agg is not None:
                        aggregates.append(agg)
                if not aggregates:
                    continue
                for metric in TRACE_METRICS:
                    vals = [a.get(metric) for a in aggregates if a.get(metric) is not None]
                    if not vals:
                        continue
                    trace_rows.append(
                        {
                            "group": group,
                            "step": int(step),
                            "length": int(length),
                            "metric": metric,
                            "n_seeds": len(vals),
                            "mean": mean(vals),
                            "sd": _sd(vals),
                            "values": [round(float(v), 8) for v in vals],
                        }
                    )

    grad_rows = []
    for step in trace_steps:
        if step == 0:
            continue
        for group, seeds in groups.items():
            grads = [grad_at_step(by_seed[s], step) for s in seeds]
            grads = [g for g in grads if g is not None]
            if not grads:
                continue
            for metric in ("total_l2",) + tuple(f"group:{g}" for g in GRAD_GROUPS):
                vals = []
                for g in grads:
                    if metric == "total_l2":
                        vals.append(float(g["total_l2"]))
                    else:
                        key = metric.split(":", 1)[1]
                        vals.append(float(g["groups_l2"].get(key, 0.0)))
                grad_rows.append(
                    {
                        "group": group,
                        "step": int(step),
                        "metric": metric,
                        "n_seeds": len(vals),
                        "mean": mean(vals),
                        "sd": _sd(vals),
                        "values": vals,
                    }
                )
    return acc_rows, trace_rows, grad_rows


def divergence_summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """When do the pre-registered old-success / old-failure groups separate?"""
    by_seed = {int(r["config"]["seed"]): r for r in runs}
    if not all(s in by_seed for s in OLD_SUCCESS_SEEDS + OLD_FAILURE_SEEDS):
        return {}
    steps = by_seed[OLD_SUCCESS_SEEDS[0]]["diagnostics"]["protocol"]["probe_steps"]
    series = []
    for step in steps:
        succ = [accuracy_at_step(by_seed[s], step) for s in OLD_SUCCESS_SEEDS]
        fail = [accuracy_at_step(by_seed[s], step) for s in OLD_FAILURE_SEEDS]
        succ = [c["ood_mean_accuracy"] for c in succ if c]
        fail = [c["ood_mean_accuracy"] for c in fail if c]
        if not succ or not fail:
            continue
        series.append(
            {
                "step": int(step),
                "old_success_ood_mean": mean(succ),
                "old_failure_ood_mean": mean(fail),
                "gap": mean(succ) - mean(fail),
                "n_success_gt_90_at_step": sum(v > 0.9 for v in succ),
                "n_failure_gt_90_at_step": sum(v > 0.9 for v in fail),
            }
        )
    crossings: dict[str, Optional[int]] = {}
    for threshold in (0.1, 0.2, 0.3, 0.5):
        crossings[f"first_gap_gt_{threshold}"] = next(
            (row["step"] for row in series if row["gap"] > threshold), None
        )
    # First step at which the mean old-success OOD is already > 0.9 while the
    # mean old-failure OOD is still <= 0.6 (near FFN level).
    split = next(
        (
            row["step"]
            for row in series
            if row["old_success_ood_mean"] > 0.9 and row["old_failure_ood_mean"] <= 0.6
        ),
        None,
    )
    return {"series": series, "gap_crossings": crossings, "first_high_vs_low_split_step": split}


def load_old_reference(root: Path) -> dict[int, dict[str, Any]]:
    refs: dict[int, dict[str, Any]] = {}
    for path in sorted(root.glob("rlt_seed*.json")):
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            refs[int(d["config"]["seed"])] = d
        except Exception:
            continue
    return refs


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            clean = {}
            for key in keys:
                value = row.get(key)
                if isinstance(value, (list, dict)):
                    value = json.dumps(value, ensure_ascii=False)
                clean[key] = value
            writer.writerow(clean)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/rlt_stabilize"))
    parser.add_argument(
        "--old-root", type=Path, default=Path("results/permutation_gpu/w128")
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or (args.root / "analysis")
    out.mkdir(parents=True, exist_ok=True)

    old = load_old_reference(args.old_root)
    old_ood = {seed: float(d["ood_mean_accuracy"]) for seed, d in old.items()}
    baseline_dir = args.root / "diag_baseline"
    baseline = load_runs(baseline_dir)
    baseline_by_seed = {int(d["config"]["seed"]): d for d in baseline}
    baseline_records = [
        run_record(baseline_by_seed[s], old_ood.get(s))
        for s in sorted(baseline_by_seed)
    ]
    acc_rows, trace_rows, grad_rows = make_group_tables(baseline)
    baseline_summary = {
        "n_runs": len(baseline_records),
        "old_reference_runs": len(old),
        "old_reference": {
            "success_count_ood_gt_90": sum(v > 0.9 for v in old_ood.values()),
            "ood": _stats(old_ood.values()),
            "ood_by_seed": old_ood,
        },
        "rerun": {
            "success_count_ood_gt_90": sum(r["success_ood_gt_90"] for r in baseline_records),
            "ood": _stats(r["final_ood"] for r in baseline_records),
            "id": _stats(r["final_id_mean"] for r in baseline_records),
            "by_seed": baseline_records,
        },
        "paired_vs_old": {
            "abs_ood_difference": _stats(
                abs(r["final_ood"] - r["old_ood"])
                for r in baseline_records
                if r["old_ood"] is not None
            ),
            "success_class_changed_seeds": [
                r["seed"]
                for r in baseline_records
                if r["old_ood"] is not None and (r["old_ood"] > 0.9) != r["success_ood_gt_90"]
            ],
        },
    }
    baseline_summary["rerun"]["success_wilson_95ci"] = wilson_interval(
        int(baseline_summary["rerun"]["success_count_ood_gt_90"]),
        len(baseline_records),
    )
    divergence = divergence_summary(baseline)

    # Interventions: each child directory is one arm. A file with config+diag is
    # treated as one run. Unknown/incomplete directories are ignored.
    interventions: dict[str, Any] = {}
    intervention_records: list[dict[str, Any]] = []
    inter_root = args.root / "interventions"
    if inter_root.exists():
        for arm_dir in sorted(p for p in inter_root.iterdir() if p.is_dir()):
            runs = load_runs(arm_dir)
            if not runs:
                continue
            recs = [run_record(r) for r in runs]
            recs.sort(key=lambda r: r["seed"])
            successes = sum(r["success_ood_gt_90"] for r in recs)
            configs = [r["config"] for r in runs]
            interventions[arm_dir.name] = {
                "n_runs": len(runs),
                "seeds": [r["seed"] for r in recs],
                "success_count_ood_gt_90": successes,
                "success_rate": successes / len(runs) if runs else None,
                "wilson_95ci": wilson_interval(successes, len(runs)),
                "ood": _stats(r["final_ood"] for r in recs),
                "id": _stats(r["final_id_mean"] for r in recs),
                "by_seed": recs,
                "configs": configs,
            }
            for rec, run in zip(recs, runs):
                c = run["config"]
                intervention_records.append(
                    {
                        "arm": arm_dir.name,
                        "seed": rec["seed"],
                        "ood_mean_accuracy": rec["final_ood"],
                        "id_mean_accuracy": rec["final_id_mean"],
                        "success_ood_gt_90": rec["success_ood_gt_90"],
                        "gate_bias_init": c.get("gate_bias_init"),
                        "init_scale": c.get("init_scale"),
                        "state_norm_mode": c.get("state_norm_mode"),
                        "lr": c.get("lr"),
                        "weight_decay": c.get("weight_decay"),
                        "warmup_frac": c.get("warmup_frac"),
                        "first_id_all_100_step": rec["first_id_all_100_step"],
                        "first_ood_mean_gt_50_step": rec["first_ood_mean_gt_50_step"],
                        "first_ood_mean_gt_90_step": rec["first_ood_mean_gt_90_step"],
                    }
                )

    summary = {
        "baseline": baseline_summary,
        "diagnostic_group_trajectories": {
            "accuracy": acc_rows,
            "trace": trace_rows,
            "gradient": grad_rows,
        },
        "ood_group_divergence": divergence,
        "interventions": interventions,
    }
    # Paired, descriptive comparison against the rerun baseline.  n=10: these
    # are counts and seed identities, not significance claims.
    baseline_rerun_by_seed = {
        int(r["seed"]): r for r in baseline_summary["rerun"]["by_seed"]
    }
    comparison: dict[str, Any] = {}
    for arm, info in interventions.items():
        by_seed = {int(r["seed"]): r for r in info["by_seed"]}
        common = sorted(set(by_seed) & set(baseline_rerun_by_seed))
        if not common:
            continue
        gained = [
            s for s in common
            if by_seed[s]["success_ood_gt_90"]
            and not baseline_rerun_by_seed[s]["success_ood_gt_90"]
        ]
        lost = [
            s for s in common
            if not by_seed[s]["success_ood_gt_90"]
            and baseline_rerun_by_seed[s]["success_ood_gt_90"]
        ]
        comparison[arm] = {
            "common_seeds": common,
            "gained_seeds": gained,
            "lost_seeds": lost,
            "mean_paired_ood_delta": mean(
                by_seed[s]["final_ood"] - baseline_rerun_by_seed[s]["final_ood"]
                for s in common
            ),
            "n_ood_gt_70": sum(by_seed[s]["final_ood"] > 0.70 for s in common),
            "n_ood_gt_80": sum(by_seed[s]["final_ood"] > 0.80 for s in common),
            "n_ood_gt_95": sum(by_seed[s]["final_ood"] > 0.95 for s in common),
        }
    summary["intervention_vs_baseline"] = comparison

    # The baseline looked as if probe gate mean at step 500 (length 16) might
    # separate the three success seeds from the other seven.  Check whether
    # this candidate early-warning statistic transfers to the stabilization arm
    # before giving it any causal interpretation.
    early_warning: dict[str, Any] = {}
    for label, runs in (("base_diag", baseline), ("init05", load_runs(inter_root / "init05"))):
        by_seed = {int(r["config"]["seed"]): r for r in runs}
        if not by_seed:
            continue
        attempt = {}
        for seed, run in by_seed.items():
            agg = trace_aggregate(run, 500, 16)
            success = float(run["ood_mean_accuracy"]) > 0.90
            attempt[seed] = {
                "success": success,
                "gate_mean_L16_step500": None if agg is None else agg.get("gate_mean_mean_over_steps"),
                "attn_entropy_norm_L16_step500": None if agg is None else agg.get("attn_entropy_norm_mean"),
            }
        succ_vals = [v["gate_mean_L16_step500"] for v in attempt.values() if v["success"] and v["gate_mean_L16_step500"] is not None]
        fail_vals = [v["gate_mean_L16_step500"] for v in attempt.values() if not v["success"] and v["gate_mean_L16_step500"] is not None]
        early_warning[label] = {
            "per_seed": attempt,
            "success_gate_range": [min(succ_vals), max(succ_vals)] if succ_vals else None,
            "failure_gate_range": [min(fail_vals), max(fail_vals)] if fail_vals else None,
            "perfect_separation": bool(
                succ_vals and fail_vals
                and (min(succ_vals) > max(fail_vals) or max(succ_vals) < min(fail_vals))
            ),
        }
    summary["early_gate_marker_check"] = early_warning
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_csv(out / "baseline_seed_table.csv", baseline_records)
    write_csv(out / "accuracy_group_trajectories.csv", acc_rows)
    write_csv(out / "trace_group_trajectories.csv", trace_rows)
    write_csv(out / "gradient_group_trajectories.csv", grad_rows)
    write_csv(out / "intervention_runs.csv", intervention_records)
    print(f"WROTE {out / 'summary.json'}")
    print(json.dumps(baseline_summary["rerun"]["ood"], ensure_ascii=False))
    print(
        "baseline successes:",
        [r["seed"] for r in baseline_records if r["success_ood_gt_90"]],
    )
    if interventions:
        print(
            json.dumps(
                {
                    k: {
                        "successes": v["success_count_ood_gt_90"],
                        "n": v["n_runs"],
                        "ood_mean": v["ood"]["mean"],
                    }
                    for k, v in interventions.items()
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
