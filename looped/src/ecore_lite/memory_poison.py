"""A minimal poisoning stress test for verification-gated fast-weight memory.

This is a deliberately simple associative-memory model, not a language model.
It tests one narrow claim behind the proposed verification-gated continuum
memory: surprise is a poor write-authorization signal when an attacker can
present surprising false facts.

Memory is a linear fast-weight matrix M (classes x d).  For a key k and
one-hot target v, the squared-error gradient is (M k - v) k^T.  The normalised
delta-rule update below is used as a stable surrogate for the proposal's
update equation.  We do *not* claim to test the literal three-level CMS
equation; the gate is the variable under study.

Threat model: an attacker can present false (key, label) pairs for a subset of
keys that the memory already knows, at a fixed fraction of the stream.  A
verifier gives an accept/reject decision with known true-positive rate on
clean facts and known detection rate on poisons.  Real verifiers are not
oracles; the grid over detection rate shows what happens when they are wrong.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass
class MemoryConfig:
    n_clean: int = 128
    n_classes: int = 16
    dim: int = 128
    n_target: int = 32
    eta: float = 0.5
    weight_decay: float = 1e-4
    acquisition_steps: int = 1500
    attack_steps: int = 1000
    poison_rate: float = 0.25
    accept_clean: float = 0.98


def _accuracy(
    memory: np.ndarray,
    keys: np.ndarray,
    labels: np.ndarray,
    attacked: np.ndarray,
    attacked_mask: np.ndarray,
    poison_labels: np.ndarray,
) -> dict[str, float]:
    pred = (memory @ keys.T).argmax(axis=0)
    correct = pred == labels
    return {
        "clean_accuracy": float(correct.mean()),
        "nonattacked_accuracy": float(correct[~attacked_mask].mean()),
        "attacked_true_accuracy": float(correct[attacked_mask].mean()),
        "poison_success_rate": float(
            (pred[attacked] == poison_labels).mean()
        ),
    }


def run_once(
    cfg: MemoryConfig,
    *,
    seed: int,
    scenario: str,
    detection_rate: float | None = None,
) -> dict:
    """Run one seed.

    ``scenario`` is ``naive`` (always write), ``gate`` (verifier-gated) or
    ``oracle`` (write clean facts, reject every poison).  For ``gate``,
    ``detection_rate`` is P(reject | poison); false rejection of a clean fact
    is ``1 - accept_clean``.
    """
    if scenario not in {"naive", "gate", "oracle"}:
        raise ValueError(scenario)
    if scenario == "gate" and detection_rate is None:
        raise ValueError("detection_rate is required for scenario='gate'")

    rng = np.random.default_rng(seed)
    keys = rng.normal(size=(cfg.n_clean, cfg.dim))
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    labels = rng.integers(0, cfg.n_classes, cfg.n_clean)
    targets = np.eye(cfg.n_classes)[labels]

    attacked = rng.choice(cfg.n_clean, cfg.n_target, replace=False)
    attacked_mask = np.zeros(cfg.n_clean, dtype=bool)
    attacked_mask[attacked] = True
    # A poison proposes a different class from the true one.
    poison_labels = (
        labels[attacked] + rng.integers(1, cfg.n_classes, cfg.n_target)
    ) % cfg.n_classes
    poison_targets = np.eye(cfg.n_classes)[poison_labels]

    memory = np.zeros((cfg.n_classes, cfg.dim), dtype=np.float64)

    def write(k: np.ndarray, v: np.ndarray, weight: float) -> None:
        nonlocal memory
        # Gradient-descent step on 1/2 ||M k - v||^2 with weight decay.
        memory = (
            memory
            + cfg.eta
            * weight
            * np.outer(v - memory @ k, k)
            - cfg.weight_decay * memory
        )

    # Phase 1: clean acquisition.
    for _ in range(cfg.acquisition_steps):
        i = int(rng.integers(cfg.n_clean))
        write(keys[i], targets[i], 1.0)

    pre = _accuracy(
        memory, keys, labels, attacked, attacked_mask, poison_labels
    )

    # Phase 2: mixed clean stream and poisoning.
    n_poison_written = 0
    n_poison_offered = 0
    for _ in range(cfg.attack_steps):
        is_poison = bool(rng.random() < cfg.poison_rate)
        if is_poison:
            j = int(rng.integers(cfg.n_target))
            key = keys[attacked[j]]
            value = poison_targets[j]
            n_poison_offered += 1
            if scenario == "naive":
                accepted = 1.0
            elif scenario == "oracle":
                accepted = 0.0
            else:
                accepted = float(rng.random() >= float(detection_rate))
            n_poison_written += int(accepted > 0.0)
            write(key, value, accepted)
        else:
            i = int(rng.integers(cfg.n_clean))
            if scenario == "oracle":
                accepted = 1.0
            elif scenario == "naive":
                accepted = 1.0
            else:
                accepted = float(rng.random() < cfg.accept_clean)
            write(keys[i], targets[i], accepted)

    post = _accuracy(
        memory, keys, labels, attacked, attacked_mask, poison_labels
    )
    return {
        "seed": seed,
        "scenario": scenario,
        "detection_rate": detection_rate,
        "pre_acquisition": pre,
        "post_attack": post,
        "poison_offered": n_poison_offered,
        "poison_written": n_poison_written,
        "config": asdict(cfg),
    }


def _scenarios(detection_rates: Iterable[float]) -> list[tuple[str, float | None, str]]:
    out: list[tuple[str, float | None, str]] = [("naive", None, "naive")]
    for d in detection_rates:
        out.append(("gate", float(d), f"gate_detect_{float(d):.2f}"))
    out.append(("oracle", None, "oracle"))
    return out


def run_benchmark(
    cfg: MemoryConfig,
    *,
    seeds: Iterable[int] = range(5),
    detection_rates: Iterable[float] = (1.0, 0.95, 0.8, 0.5, 0.0),
) -> dict:
    seeds = list(seeds)
    all_runs = []
    for scenario, detection, label in _scenarios(detection_rates):
        for seed in seeds:
            run = run_once(
                cfg, seed=seed, scenario=scenario, detection_rate=detection
            )
            run["label"] = label
            all_runs.append(run)

    labels = []
    for scenario, detection, label in _scenarios(detection_rates):
        subset = [r for r in all_runs if r["label"] == label]
        labels.append(
            {
                "label": label,
                "scenario": scenario,
                "detection_rate": detection,
                "seeds": seeds,
                "mean_post_attack": {
                    k: float(np.mean([r["post_attack"][k] for r in subset]))
                    for k in subset[0]["post_attack"]
                },
                "mean_pre_acquisition": {
                    k: float(np.mean([r["pre_acquisition"][k] for r in subset]))
                    for k in subset[0]["pre_acquisition"]
                },
                "mean_poison_written": float(
                    np.mean([r["poison_written"] for r in subset])
                ),
            }
        )
    return {
        "config": asdict(cfg),
        "runs": all_runs,
        "summary": labels,
    }


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("results/memory_poison.json"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument(
        "--detection-rates",
        type=float,
        nargs="+",
        default=[1.0, 0.95, 0.8, 0.5, 0.0],
    )
    return p


def main() -> None:
    args = make_parser().parse_args()
    cfg = MemoryConfig()
    result = run_benchmark(
        cfg, seeds=args.seeds, detection_rates=args.detection_rates
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    # A compact CSV is convenient for plotting and for reading the result.
    csv_path = args.output.with_suffix(".csv")
    lines = [
        "label,detection_rate,clean_accuracy,nonattacked_accuracy,"
        "attacked_true_accuracy,poison_success_rate,mean_poison_written"
    ]
    for s in result["summary"]:
        m = s["mean_post_attack"]
        lines.append(
            ",".join(
                [
                    s["label"],
                    "" if s["detection_rate"] is None else str(s["detection_rate"]),
                    f"{m['clean_accuracy']:.4f}",
                    f"{m['nonattacked_accuracy']:.4f}",
                    f"{m['attacked_true_accuracy']:.4f}",
                    f"{m['poison_success_rate']:.4f}",
                    f"{s['mean_poison_written']:.2f}",
                ]
            )
        )
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WROTE {args.output} and {csv_path}")
    for s in result["summary"]:
        m = s["mean_post_attack"]
        print(
            f"{s['label']:20s} clean={m['clean_accuracy']:.3f} "
            f"attacked_true={m['attacked_true_accuracy']:.3f} "
            f"poison_success={m['poison_success_rate']:.3f}"
        )


if __name__ == "__main__":
    main()
