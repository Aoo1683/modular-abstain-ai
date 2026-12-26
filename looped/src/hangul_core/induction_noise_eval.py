"""E17: ambiguity and one-corrupted-demo robustness of core-based rule inference."""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

import torch
import torch.nn.functional as F

from .induction_task import transition_loglikelihoods
from .knowledge import load_knowledge
from .task_registry import system_from_checkpoint


def _one_demo_cases(knowledge):
    cases = []
    for op in range(knowledge.n_operations):
        for a in range(knowledge.n_states):
            b = knowledge.apply_operation(a, op)
            cases.append({"gold_op": op, "obs": ((a, b),)})
    return cases


def _noisy_three_demo_cases(knowledge):
    """All three states observed, one outcome corrupted to another state."""
    cases = []
    for op in range(knowledge.n_operations):
        for corrupt_state in range(knowledge.n_states):
            true_out = knowledge.apply_operation(corrupt_state, op)
            for alt in range(knowledge.n_states):
                if alt == true_out:
                    continue
                obs = tuple(
                    (s, alt if s == corrupt_state else knowledge.apply_operation(s, op))
                    for s in range(knowledge.n_states)
                )
                cases.append({"gold_op": op, "obs": obs, "corrupt_state": corrupt_state, "corrupt_alt": alt})
    return cases


def _sum_loglikelihood(logp: torch.Tensor, obs) -> torch.Tensor:
    scores = torch.zeros(logp.shape[1], dtype=torch.float32)
    for s, y in obs:
        scores += logp[s, :, y]
    return scores


def _evaluate(logp: torch.Tensor, cases, *, label: str) -> dict[str, Any]:
    rows = []
    for case in cases:
        scores = _sum_loglikelihood(logp, case["obs"])
        posterior = F.softmax(scores, dim=-1)
        top = int(scores.argmax())
        pred_next = logp.argmax(dim=-1)  # [state, candidate op] → predicted next state
        plausible = [
            op for op in range(logp.shape[1])
            if all(int(pred_next[s, op]) == y for s, y in case["obs"])
        ]
        votes = [
            sum(int(pred_next[s, op]) == y for s, y in case["obs"])
            for op in range(logp.shape[1])
        ]
        max_votes = max(votes)
        top_vote_set = [op for op, v in enumerate(votes) if v == max_votes]
        gold = case["gold_op"]
        rows.append({
            "top1_correct": float(top == gold),
            "plausible_set_size": len(plausible),
            "gold_in_plausible": float(gold in plausible),
            "top_vote_set_size": len(top_vote_set),
            "gold_in_top_vote": float(gold in top_vote_set),
            "top1_confidence": float(posterior[top]),
            "posterior_entropy": float(-(posterior * posterior.clamp_min(1e-12).log()).sum()),
            "true_posterior": float(posterior[gold]),
        })
    n = len(rows)

    def avg(key):
        return float(mean(r[key] for r in rows))

    return {
        "label": label, "n": n,
        "top1_exact_accuracy": avg("top1_correct"),
        "plausible_set_coverage": avg("gold_in_plausible"),
        "mean_plausible_set_size": avg("plausible_set_size"),
        "top_vote_set_coverage": avg("gold_in_top_vote"),
        "mean_top_vote_set_size": avg("top_vote_set_size"),
        "top_vote_unique_fraction": float(mean(r["top_vote_set_size"] == 1 for r in rows)),
        "mean_confidence_of_argmax": avg("top1_confidence"),
        "mean_true_posterior": avg("true_posterior"),
        "mean_posterior_entropy": avg("posterior_entropy"),
    }


def main() -> None:
    k = load_knowledge("knowledge/ko_color_v1.json")
    one = _one_demo_cases(k)
    noisy = _noisy_three_demo_cases(k)
    out: dict[str, Any] = {
        "experiment": "hangul_core_e17_ambiguity_and_noisy_demonstrations",
        "task": "color_rewrite",
        "definitions": {
            "one_demo": "one demonstration; 5 candidate operations; some mappings leave two candidates consistent",
            "noisy_three_demo": "all three states observed once; exactly one outcome is replaced by the other state (2 alternatives per corrupt input)",
            "plausible_set": "candidate ops whose top-1 simulated next state equals every observed outcome",
            "top_vote_set": "candidate ops with the maximum number of exactly matched demo outcomes (error-tolerant set)",
            "chance_top1": 0.2,
        },
        "datasets": {"one_demo": len(one), "noisy_three_demo": len(noisy)},
        "runs": {},
    }
    cores = [("gru", f"results/hangul_core/e1b_matched/gru_seed{s}.pt") for s in (0, 1, 2)] + [
        ("rlt", f"results/hangul_core/e1b_matched/rlt_seed{s}.pt") for s in (0, 1, 2)
    ]
    for core_name, ckpt in cores:
        _task, system = system_from_checkpoint(ckpt)
        logp = transition_loglikelihoods(system, k.n_states, k.n_operations)
        row = {
            "one_demo": _evaluate(logp, one, label="one_demo"),
            "noisy_three_demo": _evaluate(logp, noisy, label="noisy_three_demo"),
        }
        out["runs"][f"{core_name}:{Path(ckpt).stem}"] = row
        print(core_name, Path(ckpt).stem,
              "one top1", round(row["one_demo"]["top1_exact_accuracy"], 3),
              "one set", round(row["one_demo"]["mean_plausible_set_size"], 2),
              "noisy ll", round(row["noisy_three_demo"]["top1_exact_accuracy"], 3),
              "noisy vote cover", round(row["noisy_three_demo"]["top_vote_set_coverage"], 3),
              "vote size", round(row["noisy_three_demo"]["mean_top_vote_set_size"], 2))
    for key in ("one_demo", "noisy_three_demo"):
        vals = [v[key] for v in out["runs"].values()]
        out.setdefault("aggregate", {})[key] = {
            "top1_exact_accuracy": mean(v["top1_exact_accuracy"] for v in vals),
            "plausible_set_coverage": mean(v["plausible_set_coverage"] for v in vals),
            "mean_plausible_set_size": mean(v["mean_plausible_set_size"] for v in vals),
            "top_vote_set_coverage": mean(v["top_vote_set_coverage"] for v in vals),
            "mean_top_vote_set_size": mean(v["mean_top_vote_set_size"] for v in vals),
            "mean_confidence_of_argmax": mean(v["mean_confidence_of_argmax"] for v in vals),
            "mean_true_posterior": mean(v["mean_true_posterior"] for v in vals),
            "mean_posterior_entropy": mean(v["mean_posterior_entropy"] for v in vals),
        }
    path = Path("results/hangul_core/e17_induction_noise/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps(out["aggregate"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
