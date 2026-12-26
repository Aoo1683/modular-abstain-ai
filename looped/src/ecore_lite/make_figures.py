"""Generate the non-permutation figures from saved JSON results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def memory_figure(data: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    summary = data["summary"]
    naive = next(s for s in summary if s["label"] == "naive")
    oracle = next(s for s in summary if s["label"] == "oracle")
    gates = sorted(
        [s for s in summary if s["label"].startswith("gate_")],
        key=lambda s: s["detection_rate"],
    )
    x = [s["detection_rate"] for s in gates]
    attacked = [s["mean_post_attack"]["attacked_true_accuracy"] for s in gates]
    poison = [s["mean_post_attack"]["poison_success_rate"] for s in gates]
    clean = [s["mean_post_attack"]["clean_accuracy"] for s in gates]
    naive_att = naive["mean_post_attack"]["attacked_true_accuracy"]
    naive_poison = naive["mean_post_attack"]["poison_success_rate"]
    naive_clean = naive["mean_post_attack"]["clean_accuracy"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    ax.plot(x, attacked, "o-", color="#059669", lw=1.8, label="attacked-key true accuracy")
    ax.plot(x, poison, "s-", color="#dc2626", lw=1.8, label="poison success rate")
    ax.axhline(naive_att, color="#059669", ls="--", lw=1, alpha=0.8, label="naive (un-gated) attacked accuracy")
    ax.axhline(naive_poison, color="#dc2626", ls="--", lw=1, alpha=0.8, label="naive poison success")
    ax.set_xlabel("P(reject | poison)  (verifier detection rate)")
    ax.set_ylabel("rate after attack")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(-0.03, 1.03)
    ax.set_title("A verifier gate helps only as far as it is accurate")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, frameon=False, loc="center right")

    ax = axes[1]
    labels = ["naive\n(un-gated)", "gate\ndet=0.50", "gate\ndet=0.80", "oracle"]
    clean_vals = [naive_clean, gates[1]["mean_post_attack"]["clean_accuracy"],
                  gates[2]["mean_post_attack"]["clean_accuracy"],
                  oracle["mean_post_attack"]["clean_accuracy"]]
    attacked_vals = [naive_att, gates[1]["mean_post_attack"]["attacked_true_accuracy"],
                     gates[2]["mean_post_attack"]["attacked_true_accuracy"],
                     oracle["mean_post_attack"]["attacked_true_accuracy"]]
    xx = np.arange(len(labels))
    w = 0.36
    ax.bar(xx - w / 2, clean_vals, w, color="#6b7280", label="all-fact accuracy")
    ax.bar(xx + w / 2, attacked_vals, w, color="#059669", label="attacked-key accuracy")
    ax.set_xticks(xx)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("post-attack accuracy")
    ax.set_title("Residual false accepts persist in slow memory")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--memory-json", type=Path, default=Path("results/memory_poison.json"))
    p.add_argument("--memory-figure", type=Path, default=Path("results/figures/memory_poison.png"))
    args = p.parse_args()
    memory_figure(json.loads(args.memory_json.read_text(encoding="utf-8")), args.memory_figure)
    print("WROTE", args.memory_figure)


if __name__ == "__main__":
    main()
