"""E8: extend the learned Korean surface parser to the color_branch task."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from .box_task import load_box_knowledge
from .branch_data import _make_example, load_branch_benchmark
from .cores import build_core
from .evaluate_helpers import evaluate_parser_against_benchmark
from .knowledge import load_knowledge
from .learned_parser import (
    LearnedBranchKnowledgeProxy,
    LearnedKoreanPromptParser,
    build_char_vocab,
    extract_prompt_slots,
)
from .orchestrator import HangulCoreSystem
from .train_learned_parser import _evaluate_classifier, train_classifier


BRANCH_STRESS = {
    "branch_ops": {
        "0": ["문을 반대로 바꿔", "문 상태를 반전해", "열림과 닫힘을 서로 바꿔"],
        "1": ["문이 열렸을 때만 다음 색으로", "열린 경우에만 다음 색으로", "열려 있을 때 색을 다음으로"],
        "2": ["문이 닫혔을 때만 다음 색으로", "닫힌 경우에만 다음 색으로", "닫혀 있을 때 색을 다음으로"],
        "3": ["문이 열렸을 때만 빨강과 파랑을 맞바꿔", "열린 경우에만 빨강과 파랑을 교환해", "열려 있을 때 빨강과 파랑을 서로 바꿔"],
    },
    "branch_start": {
        "0": ["처음 상태는 빨강,열림이야.", "시작 상태: 빨강,열림"],
        "1": ["처음 상태는 빨강,닫힘이야.", "시작 상태: 빨강,닫힘"],
        "2": ["처음 상태는 파랑,열림이야.", "시작 상태: 파랑,열림"],
        "3": ["처음 상태는 파랑,닫힘이야.", "시작 상태: 파랑,닫힘"],
        "4": ["처음 상태는 노랑,열림이야.", "시작 상태: 노랑,열림"],
        "5": ["처음 상태는 노랑,닫힘이야.", "시작 상태: 노랑,닫힘"],
    },
}


def _collect_train_pairs(branch_knowledge):
    pairs = {"branch_start": [], "branch_ops": []}
    for style in ("natural", "compact"):
        bm = load_branch_benchmark(style=style, data_seed=20261226)
        for e in bm.train:
            slots = extract_prompt_slots(e.prompt, "color_branch")
            assert len(slots.operation_phrases) == e.length
            pairs["branch_start"].append(
                (slots.start_phrase, branch_knowledge.state_id(e.start_state))
            )
            for phrase, op in zip(slots.operation_phrases, e.operations):
                pairs["branch_ops"].append((phrase, branch_knowledge.operation_id(op)))
    return pairs


def _eval_pairs(bm, knowledge):
    start_pairs, op_pairs = [], []
    for e in bm.ood_eval + bm.id_eval:
        slots = extract_prompt_slots(e.prompt, "color_branch")
        start_pairs.append((slots.start_phrase, knowledge.state_id(e.start_state)))
        for phrase, op in zip(slots.operation_phrases, e.operations):
            op_pairs.append((phrase, knowledge.operation_id(op)))
    return start_pairs, op_pairs


def _complete_parse(parser, bm, knowledge) -> dict[str, float]:
    n = 0
    start_ok = ops_ok = all_ok = 0
    for e in bm.ood_eval + bm.id_eval:
        p = parser.parse_branch_prompt(e.prompt)
        ok_start = p.start_state_id == knowledge.state_id(e.start_state)
        ok_ops = p.operation_ids == tuple(knowledge.operation_id(op) for op in e.operations)
        n += 1
        start_ok += int(ok_start)
        ops_ok += int(ok_ops)
        all_ok += int(ok_start and ok_ops)
    return {"n": n, "complete_all": all_ok / n, "start": start_ok / n, "ops": ops_ok / n}


def _counterfactual(parser, branch_knowledge, core_type: str) -> dict[str, Any]:
    """Same colour/ops, flip only door bit; measure sensitivity and verification."""
    ckpt = Path(f"results/hangul_core/e7_branch/{core_type}_seed0.pt")
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    core = build_core(
        cfg["core_type"], int(cfg["n_states"]), int(cfg["n_operations"]),
        **dict(cfg.get("model_kwargs", {})),
    )
    core.load_state_dict(payload["state_dict"], strict=True)
    proxy = LearnedBranchKnowledgeProxy(branch_knowledge, parser)
    system = HangulCoreSystem(proxy, core, device="cpu")
    rng = random.Random(8675309)
    pairs = []
    for color in range(3):
        for i in range(24):
            ops = tuple(rng.randrange(branch_knowledge.n_operations) for _ in range(16))
            e_open = _make_example(
                branch_knowledge, start=2 * color, ops=ops, seed=1, index=i,
                split="counterfactual", style="compact",
            )
            e_closed = _make_example(
                branch_knowledge, start=2 * color + 1, ops=ops, seed=1, index=i,
                split="counterfactual", style="compact",
            )
            a_open = system.answer(e_open.prompt)
            a_closed = system.answer(e_closed.prompt)
            gold_open = branch_knowledge.state_id(e_open.answer)
            gold_closed = branch_knowledge.state_id(e_closed.answer)
            pairs.append({
                "color": color,
                "open_verified": float(a_open.ok),
                "closed_verified": float(a_closed.ok),
                "open_answer_ok": float(a_open.predicted_state_ids[-1] == gold_open),
                "closed_answer_ok": float(a_closed.predicted_state_ids[-1] == gold_closed),
                "gold_differs": float(gold_open != gold_closed),
                "predicted_differs": float(a_open.predicted_state_ids[-1] != a_closed.predicted_state_ids[-1]),
            })
    n = len(pairs)
    diff_pairs = [p for p in pairs if p["gold_differs"]]
    return {
        "core": core_type,
        "n_pairs": n,
        "gold_differs_pairs": len(diff_pairs),
        "both_verified_rate": sum(p["open_verified"] * p["closed_verified"] for p in pairs) / n,
        "counterfactual_sensitivity_when_gold_differs": (
            sum(p["predicted_differs"] for p in diff_pairs) / len(diff_pairs)
            if diff_pairs else None
        ),
        "detailed_aggregate": {
            "open_verified": sum(p["open_verified"] for p in pairs) / n,
            "closed_verified": sum(p["closed_verified"] for p in pairs) / n,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dir", type=Path, default=Path("results/hangul_core/e8_branch_parser_seed0"))
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    branch_knowledge = load_knowledge("knowledge/ko_branch_v1.json")
    color_knowledge = load_knowledge("knowledge/ko_color_v1.json")
    box_knowledge = load_box_knowledge("knowledge/ko_box_v1.json")
    train_pairs = _collect_train_pairs(branch_knowledge)
    vocab = build_char_vocab([p[0] for pairs in train_pairs.values() for p in pairs])
    parser_model = LearnedKoreanPromptParser(
        color_knowledge, box_knowledge, branch_knowledge=branch_knowledge,
        vocab=vocab, device=args.device,
    )
    training = {}
    for idx, name in enumerate(("branch_start", "branch_ops")):
        print(f"[train branch parser] {name} steps={args.steps}", flush=True)
        training[name] = train_classifier(
            parser_model.models[name], train_pairs[name], vocab,
            steps=args.steps, batch_size=args.batch_size, lr=args.lr,
            seed=args.seed + 17 * idx, device=str(args.device),
        )
        print(f"[train branch parser] {name} train_acc={training[name]['train_accuracy']:.4f}", flush=True)
    parser_model.save(args.out_dir / "learned_parser.pt")

    bms = {style: load_branch_benchmark(style=style) for style in ("natural", "compact")}
    parse_eval = {style: _complete_parse(parser_model, bm, branch_knowledge) for style, bm in bms.items()}
    stress = {}
    for head, by_label in BRANCH_STRESS.items():
        pairs = [(phrase, int(label)) for label, phrases in by_label.items() for phrase in phrases]
        stress[head] = {
            "n": len(pairs),
            "accuracy": _evaluate_classifier(parser_model.models[head], pairs, vocab, device=str(args.device)),
        }

    integration = {}
    for core in ("gru", "rlt"):
        payload = torch.load(f"results/hangul_core/e7_branch/{core}_seed0.pt", map_location="cpu", weights_only=False)
        cfg = payload["config"]
        core_module = build_core(
            cfg["core_type"], int(cfg["n_states"]), int(cfg["n_operations"]),
            **dict(cfg.get("model_kwargs", {})),
        )
        core_module.load_state_dict(payload["state_dict"], strict=True)
        proxy = LearnedBranchKnowledgeProxy(branch_knowledge, parser_model)
        system = HangulCoreSystem(proxy, core_module, device="cpu")
        for style, bm in bms.items():
            integration[f"branch_{style}_{core}_seed0"] = evaluate_parser_against_benchmark(
                system, bm.ood_eval, system.knowledge
            )
    counterfactual = {
        core: _counterfactual(parser_model, branch_knowledge, core) for core in ("gru", "rlt")
    }
    used_params = int(sum(p.numel() for name in ("branch_start", "branch_ops") for p in parser_model.models[name].parameters()))
    summary = {
        "experiment": "hangul_core_e8_branch_learned_parser",
        "config": vars(args) | {"out_dir": str(args.out_dir)},
        "vocab_size": len(vocab),
        "trained_branch_head_parameters": used_params,
        "total_parser_parameters": parser_model.n_parameters,
        "training": training,
        "complete_prompt_parse": parse_eval,
        "stress": stress,
        "integration_ood": integration,
        "condition_counterfactual": counterfactual,
        "note": "branch phrase semantics are learned character-CNN classifiers; one-session learned parser full file includes untrained color/box heads only for class compatibility.",
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {args.out_dir / 'summary.json'}")
    print(json.dumps({
        "parse": {k: round(v["complete_all"], 3) for k, v in parse_eval.items()},
        "stress": {k: round(v["accuracy"], 3) for k, v in stress.items()},
        "integration": {k: round(v["overall"]["verified_rate"], 3) for k, v in integration.items()},
        "counterfactual": {k: round(v["both_verified_rate"], 3) for k, v in counterfactual.items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
