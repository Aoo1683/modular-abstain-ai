"""E10: train all learned parser heads with Korean paraphrase augmentation.

The held-out E5/E8 paraphrase stress sentences are never added to training;
the augmentation pools below are disjoint variants.  This tests whether
richer surface supervision closes the known unseen-paraphrase gap.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch

from .box_data import load_box_benchmark
from .box_task import BoxCoreSystem, load_box_knowledge
from .branch_data import load_branch_benchmark
from .cores import build_core
from .data import load_color_benchmark
from .evaluate_helpers import evaluate_parser_against_benchmark
from .knowledge import load_knowledge
from .learned_parser import (
    LearnedBoxKnowledgeProxy,
    LearnedBranchKnowledgeProxy,
    LearnedColorKnowledgeProxy,
    LearnedKoreanPromptParser,
    build_char_vocab,
)
from .orchestrator import HangulCoreSystem
from .realizer import KoreanTraceRealizer
from .verifier import KoreanTraceVerifier
from .train_branch_parser import BRANCH_STRESS, _collect_train_pairs, _complete_parse
from .train_learned_parser import (
    PARAPHRASE_STRESS,
    _collect_phrase_pairs,
    _evaluate_classifier,
    _predict_and_check_parser,
    train_classifier,
)


COLOR_AUG = {
    "color_ops": {
        0: ["다음 색깔로 바꿔", "색을 다음으로", "다음 색으로 이동해", "그 다음 색으로", "바로 다음 색으로"],
        1: ["이전 색깔로 바꿔", "색을 이전으로", "이전 색으로 이동해", "그 이전 색으로", "바로 이전 색으로"],
        2: ["빨간색과 파란색을 교환해", "빨간색과 파랑색을 서로 바꿔", "빨강과 파란색을 맞바꿔", "빨간색과 파란색을 서로 교환해", "빨강과 파랑을 바꿔"],
        3: ["파란색과 노란색을 교환해", "파란색과 노랑색을 서로 바꿔", "파랑과 노란색을 맞바꿔", "파란색과 노란색을 서로 교환해", "파랑과 노랑을 바꿔"],
        4: ["빨간색과 노란색을 교환해", "빨간색과 노랑색을 서로 바꿔", "빨강과 노란색을 맞바꿔", "빨간색과 노란색을 서로 교환해", "빨강과 노랑을 바꿔"],
    },
    "color_start": {
        0: ["처음 색깔은 빨간색이야.", "시작 색은 빨간색이야.", "처음 색은 빨강색이야.", "시작 색깔은 빨강색이야.", "처음 색은 빨강이야."],
        1: ["처음 색깔은 파란색이야.", "시작 색은 파란색이야.", "처음 색은 파랑색이야.", "시작 색깔은 파랑색이야.", "처음 색은 파랑이야."],
        2: ["처음 색깔은 노란색이야.", "시작 색은 노란색이야.", "처음 색은 노랑색이야.", "시작 색깔은 노랑색이야.", "처음 색은 노랑이야."],
    },
    "box_ops": {
        0: ["물건들을 왼쪽으로 한 칸씩 미뤄", "모든 물건을 왼쪽으로 이동해", "왼쪽으로 한 칸씩 밀어", "상자들을 왼쪽으로 한 칸 이동해", "왼쪽으로 한 칸씩 옮겨"],
        1: ["물건들을 오른쪽으로 한 칸씩 미뤄", "모든 물건을 오른쪽으로 이동해", "오른쪽으로 한 칸씩 밀어", "상자들을 오른쪽으로 한 칸 이동해", "오른쪽으로 한 칸씩 옮겨"],
        2: ["사과와 공을 서로 바꿔", "사과랑 공의 자리를 교환해", "사과와 공을 맞바꿔", "사과와 공을 교환해", "사과하고 공의 자리를 바꿔"],
        3: ["공과 열쇠를 서로 바꿔", "공이랑 열쇠의 자리를 교환해", "공과 열쇠를 맞바꿔", "공과 열쇠를 교환해", "공하고 열쇠의 자리를 바꿔"],
        4: ["사과와 열쇠를 서로 바꿔", "사과랑 열쇠의 자리를 교환해", "사과와 열쇠를 맞바꿔", "사과와 열쇠를 교환해", "사과하고 열쇠의 자리를 바꿔"],
    },
    "box_query": {
        0: ["왼쪽에 있는 물건은 뭐야?", "맨 왼쪽 자리엔 뭐가 있어?", "왼쪽 자리에 뭐가 있나?"],
        1: ["가운데 자리에 뭐가 있지?", "한가운데 자리엔 뭐가 있어?", "가운데 자리의 물건은 뭐야?"],
        2: ["오른쪽에 있는 물건은 뭐야?", "맨 오른쪽 자리엔 뭐가 있어?", "오른쪽 자리에 뭐가 있나?"],
    },
}


BRANCH_AUG = {
    "branch_ops": {
        0: ["문 상태를 반대로 바꿔", "문의 상태를 반대로 해", "문을 반전시켜", "문을 뒤집어", "문 상태를 반전", "문을 반대로 해"],
        1: ["문이 열려 있을 때만 다음 색으로 가", "문이 열린 동안 다음 색으로", "열린 상태에서 다음 색으로 넘어가", "문이 열려 있으면 다음 색깔로", "열림일 때 다음 색으로"],
        2: ["문이 닫혀 있을 때만 다음 색으로 가", "문이 닫힌 동안 다음 색으로", "닫힌 상태에서 다음 색으로 넘어가", "문이 닫혀 있으면 다음 색깔로", "닫힘일 때 다음 색으로"],
        3: ["문이 열려 있을 때만 빨강과 파랑을 바꿔", "문이 열린 동안 빨강과 파랑을 교환해", "열린 상태에서 빨강과 파랑을 맞바꿔", "문이 열려 있으면 빨강과 파랑을 서로 바꿔", "열림일 때 빨강과 파랑을 교환해"],
    },
}


def _to_pairs(by_label: dict[int, list[str]]) -> list[tuple[str, int]]:
    return [(phrase, int(label)) for label, phrases in by_label.items() for phrase in phrases]


def _validate_disjoint() -> None:
    for head, by_label in COLOR_AUG.items():
        held_out = {p[0] for p in _to_pairs(PARAPHRASE_STRESS[head])}
        aug = {p[0] for p in _to_pairs(by_label)}
        assert held_out.isdisjoint(aug), (head, held_out & aug)
    for head, by_label in BRANCH_AUG.items():
        held_out = {p[0] for p in _to_pairs(BRANCH_STRESS[head])}
        aug = {p[0] for p in _to_pairs(by_label)}
        assert held_out.isdisjoint(aug), (head, held_out & aug)


def _load_gru_system(task: str):
    """Load seed0 GRU for an integration smoke check."""
    if task == "color":
        ckpt = Path("results/hangul_core/e1b_matched/gru_seed0.pt")
        return "color", None, ckpt
    if task == "box":
        ckpt = Path("results/hangul_core/e2b_box_matched/gru_seed0.pt")
        return "box", None, ckpt
    if task == "branch":
        ckpt = Path("results/hangul_core/e7_branch/gru_seed0.pt")
        return "branch", None, ckpt
    raise ValueError(task)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-dir", type=Path, default=Path("results/hangul_core/e10_augmented_parser_seed0"))
    args = p.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _validate_disjoint()

    color_k = load_knowledge("knowledge/ko_color_v1.json")
    box_k = load_box_knowledge("knowledge/ko_box_v1.json")
    branch_k = load_knowledge("knowledge/ko_branch_v1.json")
    color_benches = {
        style: load_color_benchmark(style=style, train_per_length=48, eval_per_answer=16)
        for style in ("natural", "compact")
    }
    box_benches = {
        style: load_box_benchmark(style=style, train_per_length=48, eval_per_answer=16)
        for style in ("natural", "compact")
    }
    branch_benches = {
        style: load_branch_benchmark(style=style) for style in ("natural", "compact")
    }
    pairs, counts = _collect_phrase_pairs(color_k, box_k)
    branch_pairs = _collect_train_pairs(branch_k)
    pairs.update(branch_pairs)
    original_pair_counts = {head: len(value) for head, value in pairs.items()}
    for head, by_label in COLOR_AUG.items():
        pairs[head].extend(_to_pairs(by_label))
    for head, by_label in BRANCH_AUG.items():
        pairs[head].extend(_to_pairs(by_label))
    vocab = build_char_vocab([text for head_pairs in pairs.values() for text, _ in head_pairs])
    parser_model = LearnedKoreanPromptParser(
        color_k, box_k, branch_knowledge=branch_k, vocab=vocab, device=args.device
    )

    training_logs: dict[str, Any] = {}
    for idx, name in enumerate(parser_model.model_names):
        print(f"[train augmented parser] {name} n_pairs={len(pairs[name])} steps={args.steps}", flush=True)
        training_logs[name] = train_classifier(
            parser_model.models[name], pairs[name], vocab,
            steps=args.steps, batch_size=args.batch_size, lr=args.lr,
            seed=args.seed + 17 * idx, device=str(args.device),
        )
        print(f"[train augmented parser] {name} train_acc={training_logs[name]['train_accuracy']:.4f}", flush=True)
    parser_model.save(args.out_dir / "learned_parser.pt")

    parse_eval = _predict_and_check_parser(
        parser_model, color_benches, box_benches, color_k, box_k
    )
    for style, bm in branch_benches.items():
        parse_eval[f"branch_{style}_id_ood"] = _complete_parse(parser_model, bm, branch_k)

    stress = {}
    for _group, stress_set in (
        ("color_box", PARAPHRASE_STRESS),
        ("branch", BRANCH_STRESS),
    ):
        for head, by_label in stress_set.items():
            stress_pairs = _to_pairs(by_label)
            stress[head] = {
                "n": len(stress_pairs),
                "accuracy": _evaluate_classifier(
                    parser_model.models[head], stress_pairs, vocab, device=str(args.device)
                ),
            }

    integration = {}
    # Seed-0 GRU integration smoke checks (the parser was the only changed part).
    for task_name in ("color", "box", "branch"):
        if task_name == "color":
            ckpt = Path("results/hangul_core/e1b_matched/gru_seed0.pt")
            proxy = LearnedColorKnowledgeProxy(color_k, parser_model)
            system = HangulCoreSystem.from_checkpoint(ckpt, device="cpu")
            system.knowledge = proxy
            system.realizer = KoreanTraceRealizer(proxy)
            system.verifier = KoreanTraceVerifier(proxy)
            for style, bm in color_benches.items():
                integration[f"color_{style}_gru_seed0"] = evaluate_parser_against_benchmark(
                    system, bm.ood_eval, proxy
                )
        elif task_name == "box":
            ckpt = Path("results/hangul_core/e2b_box_matched/gru_seed0.pt")
            proxy = LearnedBoxKnowledgeProxy(box_k, parser_model)
            system = BoxCoreSystem.from_checkpoint(ckpt, device="cpu")
            system.knowledge = proxy
            from .box_task import BoxTraceRealizer, BoxTraceVerifier
            system.realizer = BoxTraceRealizer(proxy)
            system.verifier = BoxTraceVerifier(proxy)
            for style, bm in box_benches.items():
                integration[f"box_{style}_gru_seed0"] = evaluate_parser_against_benchmark(
                    system, bm.ood_eval, proxy
                )
        else:
            ckpt = Path("results/hangul_core/e7_branch/gru_seed0.pt")
            proxy = LearnedBranchKnowledgeProxy(branch_k, parser_model)
            system = HangulCoreSystem.from_checkpoint(ckpt, device="cpu")
            system.knowledge = proxy
            system.realizer = KoreanTraceRealizer(proxy)
            system.verifier = KoreanTraceVerifier(proxy)
            for style, bm in branch_benches.items():
                integration[f"branch_{style}_gru_seed0"] = evaluate_parser_against_benchmark(
                    system, bm.ood_eval, proxy
                )

    summary = {
        "experiment": "hangul_core_e10_augmented_learned_parser",
        "config": vars(args) | {"out_dir": str(args.out_dir)},
        "vocab_size": len(vocab),
        "parser_parameters": parser_model.n_parameters,
        "augmentation_pairs": {
            head: {"original": original_pair_counts[head], "augmented_total": len(pairs[head])}
            for head in parser_model.model_names
        },
        "training": training_logs,
        "complete_prompt_parse": parse_eval,
        "stress": stress,
        "integration_ood_gru_seed0": integration,
        "note": "held-out E5/E8 paraphrase stress sentences are disjoint from the augmentation pools; all stress sentences were seen by neither original nor augmented training.",
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {args.out_dir / 'summary.json'}")
    print(json.dumps({
        "stress": {k: round(v["accuracy"], 3) for k, v in stress.items()},
        "parse": {k: round(v.get("all", v.get("complete_all", 0)), 3) for k, v in parse_eval.items()},
        "integration": {k: round(v["overall"]["verified_rate"], 3) for k, v in integration.items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
