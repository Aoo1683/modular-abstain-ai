"""E16: evaluate hidden-rule inference from demonstrations via core rollouts."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

from .induction_task import (
    apply_inferred,
    build_color_induction,
    build_number_induction,
    infer_rule,
    parse_induction_prompt,
    transition_loglikelihoods,
)
from .knowledge import load_knowledge
from .task_registry import system_from_checkpoint


def _evaluate_system(task, system, examples):
    logp = transition_loglikelihoods(system, system.knowledge.n_states, system.knowledge.n_operations)
    rows = []
    for e in examples:
        pred_op, probs = infer_rule(e, logp)
        pred_after = apply_inferred(system, e.query_start, pred_op, e.repeats)
        gold_after = tuple(e.gold_after)
        oracle_after = apply_inferred(system, e.query_start, e.gold_op, e.repeats)
        # Verify the benchmark prompt itself is parseable without running the core.
        parsed = parse_induction_prompt(e.prompt, system.knowledge)
        assert parsed.demo_before == e.demo_before and parsed.demo_after == e.demo_after
        assert parsed.query_start == e.query_start and parsed.repeats == e.repeats
        rows.append({
            "op_correct": float(pred_op == e.gold_op),
            "apply_exact": float(pred_after == gold_after),
            "answer_correct": float(system.knowledge.state_name(pred_after[-1]) == e.gold_answer),
            "oracle_apply_exact": float(oracle_after == gold_after),
            "confidence": float(probs[pred_op]),
            "repeats": int(e.repeats),
        })
    n = len(rows)
    return {
        "n": n,
        "rule_identification_accuracy": mean(r["op_correct"] for r in rows),
        "apply_exact_accuracy": mean(r["apply_exact"] for r in rows),
        "answer_accuracy": mean(r["answer_correct"] for r in rows),
        "oracle_op_apply_exact": mean(r["oracle_apply_exact"] for r in rows),
        "mean_confidence": mean(r["confidence"] for r in rows),
        "by_repeats": {
            str(k): {m: mean(r[m] for r in rows if r["repeats"] == k) for m in ("op_correct", "apply_exact", "answer_correct")}
            for k in sorted({r["repeats"] for r in rows})
        },
    }


def main() -> None:
    color_k = load_knowledge("knowledge/ko_color_v1.json")
    number_k = load_knowledge("knowledge/ko_number_v1.json")
    color_examples = build_color_induction(color_k)
    number_examples = build_number_induction(number_k)
    result: dict[str, Any] = {
        "experiment": "hangul_core_e16_hidden_rule_induction_from_demonstrations",
        "definition": (
            "prompt gives only two before→after demonstrations and a query state; "
            "no operation name/alias is shown. Candidate operation ids are the task's finite "
            "operation alphabet. Each candidate is simulated by the trained core for one step; "
            "the likelihoods of the observed demo outcomes select the rule. The transition table "
            "is used only to construct benchmark gold, not in inference."
        ),
        "chance_rule_accuracy": 1.0 / 5.0,
        "datasets": {
            "color_rewrite": len(color_examples),
            "number_mod10": len(number_examples),
        },
        "runs": {},
    }
    # Explicit cases avoid format-string ambiguity.
    for task, examples in (("color_rewrite", color_examples), ("number_mod10", number_examples)):
        if task == "color_rewrite":
            cores = [("gru", f"results/hangul_core/e1b_matched/gru_seed{s}.pt") for s in (0, 1, 2)] + [
                ("rlt", f"results/hangul_core/e1b_matched/rlt_seed{s}.pt") for s in (0, 1, 2)
            ]
        else:
            cores = [("gru", f"results/hangul_core/e9_number/gru_seed{s}.pt") for s in (0, 1, 2)] + [
                ("rlt_long6000", f"results/hangul_core/e9_number_long6000/rlt_seed{s}_long6000.pt") for s in (0, 1, 2)
            ]
        for core_name, ckpt in cores:
            _task, system = system_from_checkpoint(ckpt)
            ev = _evaluate_system(task, system, examples)
            result["runs"][f"{task}:{core_name}:{Path(ckpt).stem}"] = {
                "checkpoint": ckpt, **ev
            }
            print(task, core_name, Path(ckpt).stem,
                  "rule", round(ev["rule_identification_accuracy"], 4),
                  "apply", round(ev["apply_exact_accuracy"], 4), flush=True)
    for task in ("color_rewrite", "number_mod10"):
        subset = [v for k, v in result["runs"].items() if k.startswith(task + ":")]
        result.setdefault("aggregate", {})[task] = {
            "n_runs": len(subset),
            "rule_identification_accuracy": mean(v["rule_identification_accuracy"] for v in subset),
            "apply_exact_accuracy": mean(v["apply_exact_accuracy"] for v in subset),
            "answer_accuracy": mean(v["answer_accuracy"] for v in subset),
        }
    path = Path("results/hangul_core/e16_induction/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps(result["aggregate"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
