"""Aggregate the width-scaling follow-up (CPU width 64 + GPU width 128).

The width-256 exploratory arm was under-trained at the fixed step budget and
is kept outside the aggregate; see results/permutation_gpu/w256_undertrained.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _load_dir(path: Path, width: int, source: str) -> list[dict]:
    runs = []
    for f in sorted(path.glob("*.json")):
        # summary.json files are not runs
        if f.name.startswith("summary") or f.name.startswith("scale"):
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        if "accuracy_by_length" not in data:
            continue
        data["_width"] = width
        data["_source"] = source
        data["_file"] = str(f)
        runs.append(data)
    return runs


def _stats(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=float)
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "sample_sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n_above_0.9": int((arr > 0.9).sum()),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cpu-dir", type=Path, default=Path("results/permutation/main"))
    p.add_argument("--gpu-root", type=Path, default=Path("results/permutation_gpu"))
    p.add_argument(
        "--output-json",
        type=Path,
        default=Path("results/permutation_gpu/scale_summary.json"),
    )
    p.add_argument(
        "--output-csv",
        type=Path,
        default=Path("results/permutation_gpu/scale_summary.csv"),
    )
    p.add_argument(
        "--figure",
        type=Path,
        default=Path("results/figures/width_scaling.png"),
    )
    args = p.parse_args()

    runs: list[dict] = []
    runs += _load_dir(args.cpu_dir, 64, "cpu")
    for width in (128, 256):
        runs += _load_dir(args.gpu_root / f"w{width}", width, "gpu")
    # Optional GPU parity runs at width 64 live elsewhere; keep them out of the
    # width curve unless explicitly placed under the root as w64_gpu.
    if (args.gpu_root / "w64_gpu").exists():
        parity = _load_dir(args.gpu_root / "w64_gpu", 64, "gpu")
    else:
        parity = []

    grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for r in runs:
        grouped[(r["_width"], r["config"]["kind"])].append(r)

    summary = {}
    for (width, kind), rs in sorted(grouped.items()):
        summary[f"w{width}:{kind}"] = {
            "width": width,
            "kind": kind,
            "source": rs[0]["_source"],
            "n_runs": len(rs),
            "seeds": sorted(r["config"]["seed"] for r in rs),
            "n_parameters": rs[0]["n_parameters"],
            "ood_mean": _stats([r["ood_mean_accuracy"] for r in rs]),
            "id_mean": _stats([r["in_distribution_mean_accuracy"] for r in rs]),
        }

    result = {"summary": summary, "runs": runs}
    if parity:
        result["gpu_w64_parity"] = [
            {
                "kind": r["config"]["kind"],
                "seed": r["config"]["seed"],
                "n_parameters": r["n_parameters"],
                "ood_mean_accuracy": r["ood_mean_accuracy"],
                "id_mean_accuracy": r["in_distribution_mean_accuracy"],
            }
            for r in parity
        ]
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = ["width,kind,source,n_runs,n_parameters,id_mean,id_sample_sd,ood_mean,ood_sample_sd"]
    for s in summary.values():
        lines.append(
            f"{s['width']},{s['kind']},{s['source']},{s['n_runs']},{s['n_parameters']},"
            f"{s['id_mean']['mean']:.6f},{s['id_mean']['sample_sd']:.6f},"
            f"{s['ood_mean']['mean']:.6f},{s['ood_mean']['sample_sd']:.6f}"
        )
    args.output_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "ffn": "#6b7280",
        "looped": "#2563eb",
        "looped_moe": "#d97706",
        "rlt": "#059669",
    }
    labels = {
        "ffn": "Unrolled transformer",
        "looped": "Looped dense",
        "looped_moe": "Looped top-1 MoE",
        "rlt": "RLT-lite",
    }
    widths = sorted({s["width"] for s in summary.values()})
    fig, axes = plt.subplots(
        1, 2, figsize=(12.0, 4.5), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    ax = axes[0]
    for kind in ["ffn", "looped", "looped_moe", "rlt"]:
        xs, ys, es = [], [], []
        for w in widths:
            s = summary.get(f"w{w}:{kind}")
            if s is None or s["n_runs"] < 2:
                continue
            xs.append(w)
            ys.append(s["ood_mean"]["mean"])
            es.append(s["ood_mean"]["sample_sd"])
        if xs:
            ax.errorbar(
                xs, ys, yerr=es, marker="o", capsize=3, lw=1.8,
                color=colors[kind], label=labels[kind],
            )
    ax.axhline(0.2, color="#9ca3af", ls=":", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(widths)
    ax.set_xticklabels([str(w) for w in widths])
    ax.set_xlabel("d_model (log2 scale)")
    ax.set_ylabel("OOD mean accuracy (L = 9, 10, 12, 16)")
    ax.set_title("Width follow-up: mean ± sample SD")
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    # Individual width-128 seed outcomes: the RLT distribution is bimodal.
    ax = axes[1]
    order = ["ffn", "looped", "looped_moe", "rlt"]
    for i, kind in enumerate(order):
        vals = sorted(
            r["ood_mean_accuracy"]
            for r in runs
            if r["_width"] == 128 and r["config"]["kind"] == kind
        )
        if not vals:
            continue
        jitter = (np.arange(len(vals)) - (len(vals) - 1) / 2.0) * 0.045
        ax.scatter(
            i + jitter,
            vals,
            s=28,
            color=colors[kind],
            alpha=0.88,
            edgecolors="white",
            linewidths=0.6,
            zorder=3,
        )
        ax.hlines(np.mean(vals), i - 0.28, i + 0.28, color="#111827", lw=1.4, zorder=4)
    ax.axhline(0.2, color="#9ca3af", ls=":", lw=1)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([labels[k] for k in order], rotation=15, ha="right", fontsize=8)
    ax.set_ylim(0, 1.03)
    ax.set_ylabel("OOD mean accuracy")
    ax.set_title("Individual seeds at d_model=128 (bar = mean)")
    ax.grid(axis="y", alpha=0.25)
    n_rlt = sum(
        1 for r in runs if r["_width"] == 128 and r["config"]["kind"] == "rlt" and r["ood_mean_accuracy"] > 0.9
    )
    n_rlt_all = sum(
        1 for r in runs if r["_width"] == 128 and r["config"]["kind"] == "rlt"
    )
    ax.text(
        3.0,
        0.925,
        f"{n_rlt}/{n_rlt_all} seeds > 0.9",
        ha="center",
        fontsize=8,
        color=colors["rlt"],
    )
    fig.tight_layout()
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Extended evaluation of the one successful d=128 RLT seed (seed 2).
    ext_json = args.gpu_root / "w128_ext" / "rlt_seed2.json"
    fresh_json = args.gpu_root / "w128_ext" / "rlt_seed2_fresh_eval.json"
    if ext_json.exists() and fresh_json.exists():
        ext = json.loads(ext_json.read_text(encoding="utf-8"))["accuracy_by_length"]
        fresh = json.loads(fresh_json.read_text(encoding="utf-8"))
        xs = sorted(int(k) for k in ext)
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        ax.plot(xs, [ext[str(x)] for x in xs], "o-", color=colors["rlt"], lw=1.8, ms=4,
                label="held-out test set (512/length)")
        fx = sorted(int(k) for k in fresh)
        ax.plot(fx, [fresh[str(x)] for x in fx], "s--", color="#111827", lw=1.3, ms=5,
                label="fresh evaluation (2048/length)")
        ax.axvline(8, color="#6b7280", ls=":", lw=1)
        ax.text(8.8, 0.3, "training max = 8", fontsize=8, color="#374151")
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(x) for x in xs], fontsize=8)
        ax.set_ylim(0.0, 1.03)
        ax.set_xlabel("number of permutation operations L")
        ax.set_ylabel("final-symbol accuracy")
        ax.set_title("RLT-lite, d_model=128, seed 2: length-general algorithm found")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, frameon=False, loc="lower left")
        fig.tight_layout()
        ext_fig = args.figure.parent / "rlt_extended_lengths.png"
        fig.savefig(ext_fig, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print("WROTE", ext_fig)

    for key, s in summary.items():
        print(
            f"{key:20s} params={s['n_parameters']:>9,} n={s['n_runs']} "
            f"ID={s['id_mean']['mean']:.3f} OOD={s['ood_mean']['mean']:.3f} "
            f"±{s['ood_mean']['sample_sd']:.3f}"
        )
    print("WROTE", args.output_json, args.output_csv, args.figure)


if __name__ == "__main__":
    main()
