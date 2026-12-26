"""E15a: evaluate reasoning cores with the knowledge rule table unused at inference.

The core receives only start-state id and operation ids (plus length).  State
names are used purely to render/compare answers after the core has predicted;
no transition table, teacher target, or verifier is consulted for prediction.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

from .box_data import load_box_benchmark
from .bracket_data import load_bracket_benchmark
from .branch_data import load_branch_benchmark
from .data import CoreSequence, load_color_benchmark
from .knowledge import load_knowledge
from .learned_parser import LearnedKoreanPromptParser
from .number_data import load_number_benchmark
from .task_registry import system_from_checkpoint


CASES = [
    (
        "color_rewrite", "results/hangul_core/e1b_matched/gru_seed0.pt",
        lambda: load_color_benchmark(style="compact", train_per_length=48, eval_per_answer=16).ood_eval,
    ),
    (
        "color_rewrite", "results/hangul_core/e1b_matched/rlt_seed0.pt",
        lambda: load_color_benchmark(style="compact", train_per_length=48, eval_per_answer=16).ood_eval,
    ),
    (
        "box_move", "results/hangul_core/e2b_box_matched/gru_seed0.pt",
        lambda: load_box_benchmark(style="compact", train_per_length=48, eval_per_answer=16).ood_eval,
    ),
    (
        "box_move", "results/hangul_core/e2b_box_matched/rlt_seed0.pt",
        lambda: load_box_benchmark(style="compact", train_per_length=48, eval_per_answer=16).ood_eval,
    ),
    (
        "color_branch", "results/hangul_core/e7_branch/gru_seed0.pt",
        lambda: load_branch_benchmark(style="compact").ood_eval,
    ),
    (
        "color_branch", "results/hangul_core/e7_branch/rlt_seed0.pt",
        lambda: load_branch_benchmark(style="compact").ood_eval,
    ),
    (
        "number_mod10", "results/hangul_core/e9_number/gru_seed0.pt",
        lambda: load_number_benchmark(style="compact").ood_eval,
    ),
    (
        "number_mod10", "results/hangul_core/e9_number_long6000/rlt_seed0_long6000.pt",
        lambda: load_number_benchmark(style="compact").ood_eval,
    ),
    (
        "bracket_depth", "results/hangul_core/e12_bracket/gru_seed0.pt",
        lambda: load_bracket_benchmark(style="compact").ood_eval,
    ),
    (
        "bracket_depth", "results/hangul_core/e12_bracket/rlt_seed0.pt",
        lambda: load_bracket_benchmark(style="compact").ood_eval,
    ),
]


def _evaluate(system, knowledge, examples: list[Any]) -> dict[str, Any]:
    thought_ok = 0
    answer_ok = 0
    lengths: dict[str, list[float]] = {}
    for e in examples:
        start = knowledge.state_id(e.start_state)
        op_ids = tuple(knowledge.operation_id(op) for op in e.operations)
        # Deliberately garbage targets: _predict_after only reads start/ops/length.
        seq = CoreSequence(start, op_ids, tuple(0 for _ in op_ids))
        after = system._predict_after([seq])[0]
        gold = tuple(knowledge.state_id(s) for s in e.state_trace[1:])
        thought_ok += int(after == gold)
        if knowledge.task == "box_move":
            qpos = knowledge.positions.index(e.query)
            answer = knowledge.answer_for_state(after[-1], qpos)
        else:
            answer = knowledge.state_name(after[-1])
        answer_ok += int(answer == e.answer)
        lengths.setdefault(str(e.length), []).append(float(after == gold))
    n = len(examples)
    return {
        "n": n,
        "core_only_thought_exact": thought_ok / n,
        "core_only_answer_accuracy": answer_ok / n,
        "by_length": {k: {"n": len(v), "thought_exact": mean(v)} for k, v in sorted(lengths.items(), key=lambda kv: int(kv[0]))},
    }


def main() -> None:
    results: dict[str, Any] = {
        "experiment": "hangul_core_e15a_core_only_weak_knowledge",
        "definition": (
            "core prediction uses only start-state id, operation ids, length; "
            "state names are used only after prediction for rendering/evaluation; "
            "no transition table, verifier, or teacher target is read by the core"
        ),
        "runs": {},
    }
    for task, ckpt, get_examples in CASES:
        system = system_from_checkpoint(Path(ckpt))[1]
        ev = _evaluate(system, system.knowledge, get_examples())
        results["runs"][f"{task}:{Path(ckpt).stem}"] = {"checkpoint": ckpt, **ev}
        print(task, Path(ckpt).stem, ev["core_only_thought_exact"], ev["core_only_answer_accuracy"], flush=True)

    # With a corrupted transition table, a verifier would reject the core's
    # original answer; the core-only prediction is unaffected because it never
    # reads that table. This is the E4 negative-control connection.
    raw = json.loads(Path("knowledge/ko_color_v1.json").read_text(encoding="utf-8"))
    for op in raw["operations"]:
        op["transition"] = [int((v + 1) % 3) for v in op["transition"]]
    from .knowledge import KoreanKnowledgePack
    corrupt = KoreanKnowledgePack.from_dict(raw)
    sys_gru = system_from_checkpoint(Path("results/hangul_core/e1b_matched/gru_seed0.pt"))[1]
    examples = load_color_benchmark(style="compact", train_per_length=48, eval_per_answer=16).ood_eval
    greedy = _evaluate(sys_gru, corrupt, examples)
    results["corrupted_transition_table_core_only"] = greedy
    # Reference: original-table core-only result.
    results["corrupted_table_note"] = (
        "transition table shifted +1 mod 3 while only state names are used for "
        "rendering/evaluation; the core's learned computation is unchanged. "
        "Verifier would reject it (E4 reported 0/192 verified)."
    )
    path = Path("results/hangul_core/e15_core_only/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print("corrupt-table core-only thought exact", greedy["core_only_thought_exact"])


if __name__ == "__main__":
    main()
