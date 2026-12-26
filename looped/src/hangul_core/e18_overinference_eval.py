"""E18: evidence-gated rule inference to avoid over-inference."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

import torch

from .induction_task import (
    build_color_induction,
    build_number_induction,
    render_rule_decision,
    rule_evidence,
    transition_loglikelihoods,
)
from .induction_noise_eval import _noisy_three_demo_cases, _one_demo_cases
from .knowledge import load_knowledge
from .task_registry import system_from_checkpoint


def _forced_top1(logp: torch.Tensor, obs) -> int:
    scores = torch.zeros(logp.shape[1], dtype=torch.float32)
    for b, a in obs:
        scores += logp[b, :, a]
    return int(scores.argmax())


def _dedupe_clean(examples):
    seen = set()
    out = []
    for e in examples:
        key = (e.demo_before, e.demo_after)
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out


def main() -> None:
    color_k = load_knowledge("knowledge/ko_color_v1.json")
    number_k = load_knowledge("knowledge/ko_number_v1.json")
    clean_color = _dedupe_clean(build_color_induction(color_k))
    clean_number = _dedupe_clean(build_number_induction(number_k))
    one_demo = _one_demo_cases(color_k)
    noisy = _noisy_three_demo_cases(color_k)
    datasets = {
        "clean_color_2demo": [
            {"obs": tuple(zip(e.demo_before, e.demo_after)), "gold_op": e.gold_op}
            for e in clean_color
        ],
        "clean_number_2demo": [
            {"obs": tuple(zip(e.demo_before, e.demo_after)), "gold_op": e.gold_op}
            for e in clean_number
        ],
        "color_1demo": one_demo,
        "color_noisy_3demo": noisy,
    }
    out: dict[str, Any] = {
        "experiment": "hangul_core_e18_evidence_gated_inference",
        "policy": {
            "decided": "exactly one candidate matches every demo -> answer",
            "ambiguous": "more than one candidate matches every demo -> ask for another demo",
            "inconsistent": "no candidate matches all demos -> state inconsistency, no answer",
        },
        "datasets": {name: len(cases) for name, cases in datasets.items()},
        "runs": {},
    }
    cores = [("gru", f"results/hangul_core/e1b_matched/gru_seed{s}.pt") for s in (0, 1, 2)] + [
        ("rlt", f"results/hangul_core/e1b_matched/rlt_seed{s}.pt") for s in (0, 1, 2)
    ]
    number_systems = [
        ("number_gru", "results/hangul_core/e9_number/gru_seed0.pt")
    ]

    def evaluate(task_system_cases, kind):
        rows = []
        for name, cases in task_system_cases:
            for c in cases:
                obs = c["obs"]
                decision = rule_evidence(
                    [b for b, _ in obs], [a for _, a in obs], kind["logp"]
                )
                top1 = _forced_top1(kind["logp"], obs)
                replied = render_rule_decision(
                    kind["knowledge"], decision,
                    answer=None,
                )
                rows.append({
                    "status": decision["status"],
                    "forced_top1_correct": float(top1 == c["gold_op"]),
                    "decided_correct": float(decision["status"] == "decided" and decision["candidates"][0] == c["gold_op"]),
                    "wrong_decided": float(decision["status"] == "decided" and decision["candidates"][0] != c["gold_op"]),
                    "reply_has_more_please": float("예시를 하나 더" in replied),
                })
        n = len(rows)
        decided = [r for r in rows if r["status"] == "decided"]
        ambiguous = [r for r in rows if r["status"] == "ambiguous"]
        inconsistent = [r for r in rows if r["status"] == "inconsistent"]
        return {
            "n": n, "status_counts": {
                "decided": len(decided), "ambiguous": len(ambiguous), "inconsistent": len(inconsistent)
            },
            "forced_top1_accuracy": mean(r["forced_top1_correct"] for r in rows),
            "commit_rate": len(decided) / n,
            "abstention_rate": (n - len(decided)) / n,
            "decision_accuracy_when_committed": (
                sum(r["decided_correct"] for r in decided) / len(decided) if decided else None
            ),
            "wrong_confident_commit_rate": sum(r["wrong_decided"] for r in rows) / n,
        }

    color_systems = []
    for core_name, ckpt in cores:
        _task, system = system_from_checkpoint(ckpt)
        color_systems.append((core_name, Path(ckpt).stem, system))
    # Number clean dataset uses the number GRU seed0 logp; its policy behaviour is
    # not the focus of E18 but provides a second clean distribution.
    number_system = number_systems[0][1]
    _, ns = system_from_checkpoint(number_system)
    ns_logp = transition_loglikelihoods(ns, number_k.n_states, number_k.n_operations)
    number_clean_result = evaluate(
        [("clean_number_2demo", datasets["clean_number_2demo"])],
        {"logp": ns_logp, "knowledge": number_k},
    )
    per_case_runs = {}
    for core_name, stem, system in color_systems:
        logp = transition_loglikelihoods(system, color_k.n_states, color_k.n_operations)
        per_case_runs[f"{core_name}:{stem}"] = {
            name: evaluate([(name, datasets[name])], {"logp": logp, "knowledge": color_k})
            for name in ("clean_color_2demo", "color_1demo", "color_noisy_3demo")
        }
    out["runs"] = per_case_runs
    out["number_clean_run"] = number_clean_result
    # All six color checkpoints gave identical aggregate metrics in E17; aggregate them too.
    out["aggregate"] = {}
    for name in ("clean_color_2demo", "color_1demo", "color_noisy_3demo"):
        vals = [v[name] for v in per_case_runs.values()]
        out["aggregate"][name] = {
            "n": vals[0]["n"],
            "forced_top1_accuracy": mean(v["forced_top1_accuracy"] for v in vals),
            "commit_rate": mean(v["commit_rate"] for v in vals),
            "abstention_rate": mean(v["abstention_rate"] for v in vals),
            "decision_accuracy_when_committed": mean(
                v["decision_accuracy_when_committed"] for v in vals
                if v["decision_accuracy_when_committed"] is not None
            ) if any(v["decision_accuracy_when_committed"] is not None for v in vals) else None,
            "wrong_confident_commit_rate": mean(v["wrong_confident_commit_rate"] for v in vals),
            "status_counts": vals[0]["status_counts"],
        }
    path = Path("results/hangul_core/e18_overinference/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps(out["aggregate"], ensure_ascii=False, indent=2))
    print("number clean", json.dumps(number_clean_result, ensure_ascii=False))


if __name__ == "__main__":
    main()
