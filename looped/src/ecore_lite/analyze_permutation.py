"""Aggregate the seed runs and draw the length-generalisation figure."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_runs(path: Path) -> list[dict]:
    runs = []
    for f in sorted(path.glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        data["_file"] = f.name
        runs.append(data)
    return runs


def summarize(runs: list[dict]) -> dict:
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_kind[r["config"]["kind"]].append(r)
    out = {}
    for kind, rs in sorted(by_kind.items()):
        lengths = sorted({int(x) for r in rs for x in r["accuracy_by_length"]})
        acc = {
            str(L): [
                r["accuracy_by_length"].get(str(L)) for r in rs
            ]
            for L in lengths
        }
        seeds = [r["config"]["seed"] for r in rs]
        out[kind] = {
            "n_runs": len(rs),
            "seeds": seeds,
            "n_parameters": [r["n_parameters"] for r in rs],
            "in_distribution_mean_accuracy": [
                r["in_distribution_mean_accuracy"] for r in rs
            ],
            "ood_mean_accuracy": [r["ood_mean_accuracy"] for r in rs],
            "accuracy_by_length_mean": {
                L: float(np.mean([v for v in vals if v is not None]))
                for L, vals in acc.items()
            },
            "accuracy_by_length_std": {
                L: float(
                    np.std(
                        [v for v in vals if v is not None],
                        ddof=1 if sum(v is not None for v in vals) > 1 else 0,
                    )
                )
                for L, vals in acc.items()
            },
        }
    return out


def make_figure(runs: list[dict], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_kind[r["config"]["kind"]].append(r)
    colors = {
        "ffn": "#6b7280",
        "looped": "#2563eb",
        "looped_moe": "#d97706",
        "rlt": "#059669",
    }
    labels = {
        "ffn": "Unrolled transformer (depth 8)",
        "looped": "Looped dense (1 block x 8)",
        "looped_moe": "Looped top-1 MoE (4 experts x 8)",
        "rlt": "RLT-lite (token recurrence)",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    max_len = 16
    for kind, rs in by_kind.items():
        lengths = sorted({int(x) for r in rs for x in r["accuracy_by_length"]})
        means = [
            np.mean([r["accuracy_by_length"][str(L)] for r in rs if str(L) in r["accuracy_by_length"]])
            for L in lengths
        ]
        stds = [
            np.std(
                [r["accuracy_by_length"][str(L)] for r in rs if str(L) in r["accuracy_by_length"]],
                ddof=1 if len(rs) > 1 else 0,
            )
            for L in lengths
        ]
        ax.plot(lengths, means, marker="o", ms=4, lw=1.8, label=labels.get(kind, kind), color=colors.get(kind))
        ax.fill_between(lengths, np.array(means) - stds, np.array(means) + stds, alpha=0.12, color=colors.get(kind))
    ax.axvline(8, color="#111827", ls="--", lw=1)
    ax.text(8.15, 0.2, "train max = 8", fontsize=8, color="#374151")
    ax.axhline(0.2, color="#9ca3af", ls=":", lw=1)
    ax.set_xlabel("number of permutation operations L")
    ax.set_ylabel("final-symbol accuracy")
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlim(0.5, max_len + 0.5)
    ax.set_xticks([1, 2, 4, 6, 8, 9, 10, 12, 16])
    ax.set_title("Length extrapolation on permutation composition")
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    ax.grid(alpha=0.25)

    ax = axes[1]
    kinds = list(by_kind)
    ood_mean = [np.mean([r["ood_mean_accuracy"] for r in by_kind[k]]) for k in kinds]
    ood_std = [
        np.std(
            [r["ood_mean_accuracy"] for r in by_kind[k]],
            ddof=1 if len(by_kind[k]) > 1 else 0,
        )
        for k in kinds
    ]
    params = [by_kind[k][0]["n_parameters"] / 1e3 for k in kinds]
    y = np.arange(len(kinds))
    ax.barh(y, ood_mean, xerr=ood_std, color=[colors.get(k, "#999") for k in kinds], alpha=0.85, height=0.6, capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{labels.get(k,k)}\n({p:.0f}k params)" for k, p in zip(kinds, params)], fontsize=7.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("OOD mean accuracy (L > 8)")
    ax.set_title("Out-of-distribution mean")
    ax.axvline(0.2, color="#9ca3af", ls=":", lw=1)
    ax.grid(axis="x", alpha=0.25)
    for i, m in enumerate(ood_mean):
        ax.text(max(m + 0.03, 0.23), i, f"{m:.2f}", va="center", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, default=Path("results/permutation/main"))
    p.add_argument("--output-json", type=Path, default=Path("results/permutation/summary.json"))
    p.add_argument("--output-csv", type=Path, default=Path("results/permutation/summary.csv"))
    p.add_argument("--figure", type=Path, default=Path("results/figures/permutation_ood.png"))
    args = p.parse_args()
    runs = load_runs(args.input_dir)
    if not runs:
        raise SystemExit(f"no JSON runs in {args.input_dir}")
    summary = summarize(runs)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    rows = ["kind,seed,n_parameters,id_mean,ood_mean"]
    for r in runs:
        rows.append(
            f"{r['config']['kind']},{r['config']['seed']},{r['n_parameters']},"
            f"{r['in_distribution_mean_accuracy']:.6f},{r['ood_mean_accuracy']:.6f}"
        )
    args.output_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    make_figure(runs, args.figure)
    print(f"runs={len(runs)}")
    for kind, s in summary.items():
        print(
            f"{kind:12s} n={s['n_runs']} seeds={s['seeds']} "
            f"params={s['n_parameters']} "
            f"ID={np.mean(s['in_distribution_mean_accuracy']):.3f} "
            f"OOD={np.mean(s['ood_mean_accuracy']):.3f} +/- "
            f"{np.std(s['ood_mean_accuracy'], ddof=1 if len(s['ood_mean_accuracy']) > 1 else 0):.3f}"
        )
    print("WROTE", args.output_json, args.output_csv, args.figure)


if __name__ == "__main__":
    main()
