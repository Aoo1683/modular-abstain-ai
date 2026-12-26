"""Train small learned Korean phrase classifiers and evaluate the integrated parser.

The reasoning cores, realizers and verifiers are unchanged.  This experiment
tests whether the hand-written lexical alias table can be replaced by learned
character-level Korean phrase models while retaining OOD state-tracking scores.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .box_data import load_box_benchmark
from .box_task import BoxCoreSystem, BoxKnowledgePack, load_box_knowledge
from .cores import build_core
from .data import load_color_benchmark
from .evaluate_helpers import evaluate_parser_against_benchmark
from .knowledge import KoreanKnowledgePack, load_knowledge
from .learned_parser import (
    LearnedBoxKnowledgeProxy,
    LearnedColorKnowledgeProxy,
    LearnedKoreanPromptParser,
    build_char_vocab,
    encode_char_texts,
    extract_prompt_slots,
)
from .orchestrator import HangulCoreSystem


PARAPHRASE_STRESS: dict[str, dict[str, list[str]]] = {
    "color_ops": {
        "0": ["그다음 색으로 가", "다음 색깔로 넘어가", "한 단계 다음 색으로"],
        "1": ["그 이전 색으로 돌아가", "이전 색깔로 가", "한 단계 이전 색으로"],
        "2": ["빨간색과 파란색을 서로 바꿔", "빨강과 파랑의 자리를 교환해", "빨간색과 파랑색을 맞바꿔"],
        "3": ["파란색과 노란색을 서로 바꿔", "파랑과 노랑의 자리를 교환해", "파란색과 노랑색을 맞바꿔"],
        "4": ["빨간색과 노란색을 서로 바꿔", "빨강과 노랑의 자리를 교환해", "빨간색과 노랑색을 맞바꿔"],
    },
    "color_start": {
        "0": ["처음 색은 빨간색이야.", "시작 색깔은 빨간색이야."],
        "1": ["처음 색은 파란색이야.", "시작 색깔은 파란색이야."],
        "2": ["처음에는 노란색이야.", "시작 색깔은 노란색이야."],
    },
    "box_ops": {
        "0": ["상자들을 모두 왼쪽으로 한 칸 옮겨", "물건을 전부 왼쪽으로 한 칸 돌려", "모두 왼쪽으로 이동해"],
        "1": ["상자들을 모두 오른쪽으로 한 칸 옮겨", "물건을 전부 오른쪽으로 돌려", "모두 오른쪽으로 이동해"],
        "2": ["사과랑 공을 서로 바꿔", "사과와 공의 자리를 교환해", "사과하고 공을 맞바꿔"],
        "3": ["공이랑 열쇠를 서로 바꿔", "공과 열쇠의 자리를 교환해", "공하고 열쇠를 맞바꿔"],
        "4": ["사과랑 열쇠를 서로 바꿔", "사과와 열쇠의 자리를 교환해", "사과하고 열쇠를 맞바꿔"],
    },
    "box_query": {
        "0": ["맨 왼쪽에는 뭐가 있지?", "왼쪽 자리의 물건은?"],
        "1": ["가운데 자리에 뭐가 있어?", "한가운데에는 뭐가 있지?"],
        "2": ["맨 오른쪽에는 뭐가 있지?", "오른쪽 자리의 물건은?"],
    },
}


def _collect_phrase_pairs(
    color_knowledge: KoreanKnowledgePack,
    box_knowledge: BoxKnowledgePack,
) -> tuple[dict[str, list[tuple[str, int]]], dict[str, Any]]:
    pairs: dict[str, list[tuple[str, int]]] = {
        "color_start": [], "color_ops": [], "box_start": [], "box_ops": [], "box_query": []
    }
    counts = {"color": {}, "box": {}}
    color_bms = {
        style: load_color_benchmark(style=style, train_per_length=48, eval_per_answer=16)
        for style in ("natural", "compact")
    }
    box_bms = {
        style: load_box_benchmark(style=style, train_per_length=48, eval_per_answer=16)
        for style in ("natural", "compact")
    }
    for style, bm in color_bms.items():
        counts["color"][style] = len(bm.train)
        for e in bm.train:
            slots = extract_prompt_slots(e.prompt, "color_rewrite")
            assert len(slots.operation_phrases) == e.length
            pairs["color_start"].append((slots.start_phrase, color_knowledge.state_id(e.start_state)))
            for phrase, op in zip(slots.operation_phrases, e.operations):
                pairs["color_ops"].append((phrase, color_knowledge.operation_id(op)))
    for style, bm in box_bms.items():
        counts["box"][style] = len(bm.train)
        for e in bm.train:
            slots = extract_prompt_slots(e.prompt, "box_move")
            assert len(slots.operation_phrases) == e.length
            assert slots.query_phrase is not None
            pairs["box_start"].append((slots.start_phrase, box_knowledge.state_id(e.start_state)))
            pairs["box_query"].append(
                (slots.query_phrase, box_knowledge.positions.index(e.query))
            )
            for phrase, op in zip(slots.operation_phrases, e.operations):
                pairs["box_ops"].append((phrase, box_knowledge.operation_id(op)))
    return pairs, counts


def _evaluate_classifier(
    model,
    pairs: Sequence[tuple[str, int]],
    vocab: dict[str, int],
    *,
    batch_size: int = 256,
    device: str = "cpu",
) -> float:
    model.eval()
    correct = 0
    with torch.inference_mode():
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            ids, mask = encode_char_texts([p[0] for p in chunk], vocab)
            logits = model(ids.to(device), mask.to(device))
            pred = logits.argmax(dim=-1).cpu().tolist()
            correct += sum(int(a == p[1]) for a, p in zip(pred, chunk))
    return correct / len(pairs) if pairs else 0.0


def train_classifier(
    model,
    pairs: Sequence[tuple[str, int]],
    vocab: dict[str, int],
    *,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: str = "cpu",
) -> dict[str, Any]:
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()
    t0 = time.perf_counter()
    last_loss = 0.0
    for step in range(steps):
        indices = torch.randint(0, len(pairs), (batch_size,), generator=gen).tolist()
        chosen = [pairs[i] for i in indices]
        ids, mask = encode_char_texts([p[0] for p in chosen], vocab)
        labels = torch.tensor([p[1] for p in chosen], dtype=torch.long)
        logits = model(ids.to(device), mask.to(device))
        loss = F.cross_entropy(logits, labels.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last_loss = float(loss.detach())
    train_acc = _evaluate_classifier(model, pairs, vocab, device=device)
    return {
        "steps": steps, "batch_size": batch_size, "lr": lr, "seed": seed,
        "last_batch_loss": last_loss, "train_accuracy": train_acc,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _phrase_pairs_for_split(
    bm,
    task: str,
    knowledge,
    split: str,
) -> dict[str, list[tuple[str, int]]]:
    examples = getattr(bm, split)
    out = {f"{'color' if task == 'color_rewrite' else 'box'}_{slot}": [] for slot in
           (("start", "ops") if task == "color_rewrite" else ("start", "ops", "query"))}
    for e in examples:
        slots = extract_prompt_slots(e.prompt, task)
        if task == "color_rewrite":
            out["color_start"].append((slots.start_phrase, knowledge.state_id(e.start_state)))
            for phrase, op in zip(slots.operation_phrases, e.operations):
                out["color_ops"].append((phrase, knowledge.operation_id(op)))
        else:
            out["box_start"].append((slots.start_phrase, knowledge.state_id(e.start_state)))
            out["box_ops"].extend(
                (phrase, knowledge.operation_id(op))
                for phrase, op in zip(slots.operation_phrases, e.operations)
            )
            assert slots.query_phrase is not None
            out["box_query"].append(
                (slots.query_phrase, knowledge.positions.index(e.query))
            )
    return out


def _stress_accuracy(parser: LearnedKoreanPromptParser) -> dict[str, Any]:
    out = {}
    for model_name, by_label in PARAPHRASE_STRESS.items():
        pairs = [
            (phrase, int(label))
            for label, phrases in by_label.items()
            for phrase in phrases
        ]
        out[model_name] = {
            "n": len(pairs),
            "accuracy": _evaluate_classifier(parser.models[model_name], pairs, parser.vocab),
        }
    return out


def _predict_and_check_parser(
    parser: LearnedKoreanPromptParser,
    color_benches: dict[str, Any],
    box_benches: dict[str, Any],
    color_knowledge: KoreanKnowledgePack,
    box_knowledge: BoxKnowledgePack,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for style, bm in color_benches.items():
        for split in ("id_eval", "ood_eval"):
            examples = getattr(bm, split)
            counts = {"start": 0, "ops": 0, "all": 0}
            for e in examples:
                p = parser.parse_color_prompt(e.prompt)
                start_ok = p.start_state_id == color_knowledge.state_id(e.start_state)
                ops_ok = p.operation_ids == tuple(
                    color_knowledge.operation_id(op) for op in e.operations
                )
                counts["start"] += int(start_ok)
                counts["ops"] += int(ops_ok)
                counts["all"] += int(start_ok and ops_ok)
            n = len(examples)
            result[f"color_{style}_{split}"] = {"n": n, **{k: v / n for k, v in counts.items()}}
    for style, bm in box_benches.items():
        for split in ("id_eval", "ood_eval"):
            examples = getattr(bm, split)
            counts = {"start": 0, "ops": 0, "query": 0, "all": 0}
            for e in examples:
                p = parser.parse_box_prompt(e.prompt)
                start_ok = p.start_state_id == box_knowledge.state_id(e.start_state)
                ops_ok = p.operation_ids == tuple(
                    box_knowledge.operation_id(op) for op in e.operations
                )
                query_ok = p.query_position == e.query
                counts["start"] += int(start_ok)
                counts["ops"] += int(ops_ok)
                counts["query"] += int(query_ok)
                counts["all"] += int(start_ok and ops_ok and query_ok)
            n = len(examples)
            result[f"box_{style}_{split}"] = {"n": n, **{k: v / n for k, v in counts.items()}}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dir", type=Path, default=Path("results/hangul_core/e5_learned_parser"))
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    color_knowledge = load_knowledge("knowledge/ko_color_v1.json")
    box_knowledge = load_box_knowledge("knowledge/ko_box_v1.json")
    color_benches = {
        style: load_color_benchmark(style=style, train_per_length=48, eval_per_answer=16)
        for style in ("natural", "compact")
    }
    box_benches = {
        style: load_box_benchmark(style=style, train_per_length=48, eval_per_answer=16)
        for style in ("natural", "compact")
    }
    pairs, counts = _collect_phrase_pairs(color_knowledge, box_knowledge)
    # Fit vocabulary on training text only (never on ID/OOD/eval prompts).
    train_texts = [text for group in pairs.values() for text, _ in group]
    vocab = build_char_vocab(train_texts)
    parser_model = LearnedKoreanPromptParser(
        color_knowledge, box_knowledge, vocab=vocab, device=device
    )
    n_params = parser_model.n_parameters
    training_logs: dict[str, Any] = {}
    for index, name in enumerate(parser_model.MODEL_NAMES):
        print(f"[train parser] {name} steps={args.steps} n_pairs={len(pairs[name])}", flush=True)
        training_logs[name] = train_classifier(
            parser_model.models[name], pairs[name], vocab,
            steps=args.steps, batch_size=args.batch_size, lr=args.lr,
            seed=args.seed + 17 * index, device=str(device),
        )
        print(f"[train parser] {name} train_acc={training_logs[name]['train_accuracy']:.4f}", flush=True)
    parser_model.save(out_dir / "learned_parser.pt")

    # Occurrence-level accuracy on held-out ID/OOD prompts (both surface styles).
    phrase_eval: dict[str, Any] = {}
    for task_name, bm_dict, k in (
        ("color", color_benches, color_knowledge), ("box", box_benches, box_knowledge)
    ):
        task = "color_rewrite" if task_name == "color" else "box_move"
        for style, bm in bm_dict.items():
            for split in ("id_eval", "ood_eval"):
                eval_pairs = _phrase_pairs_for_split(bm, task, k, split)
                for head, pairs_for_head in eval_pairs.items():
                    phrase_eval.setdefault(head, {}).setdefault(style, {})[split] = {
                        "n": len(pairs_for_head),
                        "accuracy": _evaluate_classifier(
                            parser_model.models[head], pairs_for_head, vocab, device=str(device)
                        ),
                    }
    parse_eval = _predict_and_check_parser(
        parser_model, color_benches, box_benches, color_knowledge, box_knowledge
    )
    stress = _stress_accuracy(parser_model)

    # Integrate into the actual E1b/E2b cores (seed 0 of each core), keeping core
    # and verifier code untouched; only the prompt->symbols parser is replaced.
    integration: dict[str, Any] = {}
    # Color integration.
    for core in ("gru", "rlt"):
        ckpt = Path(f"results/hangul_core/e1b_matched/{core}_seed0.pt")
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = payload["config"]
        core_module = build_core(
            cfg["core_type"], int(cfg["n_states"]), int(cfg["n_operations"]),
            **dict(cfg.get("model_kwargs", {})),
        )
        core_module.load_state_dict(payload["state_dict"], strict=True)
        proxy = LearnedColorKnowledgeProxy(color_knowledge, parser_model)
        system = HangulCoreSystem(proxy, core_module, device="cpu")
        for style, bm in color_benches.items():
            evaluation = evaluate_parser_against_benchmark(system, bm.ood_eval, system.knowledge)
            integration[f"color_{style}_{core}_seed0"] = evaluation
    # Box integration.
    for core in ("gru", "rlt"):
        ckpt = Path(f"results/hangul_core/e2b_box_matched/{core}_seed0.pt")
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = payload["config"]
        core_module = build_core(
            cfg["core_type"], int(cfg["n_states"]), int(cfg["n_operations"]),
            **dict(cfg.get("model_kwargs", {})),
        )
        core_module.load_state_dict(payload["state_dict"], strict=True)
        proxy = LearnedBoxKnowledgeProxy(box_knowledge, parser_model)
        system = BoxCoreSystem(proxy, core_module, device="cpu")
        for style, bm in box_benches.items():
            evaluation = evaluate_parser_against_benchmark(system, bm.ood_eval, system.knowledge)
            integration[f"box_{style}_{core}_seed0"] = evaluation

    summary = {
        "experiment": "hangul_core_e5_learned_korean_parser",
        "config": vars(args) | {"out_dir": str(out_dir)},
        "n_parameters_parser": n_params,
        "phrase_training_counts": counts,
        "vocab_size": len(vocab),
        "training": training_logs,
        "phrase_eval": phrase_eval,
        "complete_prompt_parse_eval": parse_eval,
        "paraphrase_stress": stress,
        "integration_ood": integration,
        "note": (
            "Slot structure (lines/comma markers) is read deterministically; semantic labels "
            "are predicted by character-CNN classifiers trained only on train prompts. "
            "Paraphrase stress phrases are manually written and never seen in training."
        ),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"WROTE {out_dir / 'summary.json'}")
    print(json.dumps({
        "parser_parameters": n_params,
        "complete_parse": {k: round(v["all"], 3) for k, v in parse_eval.items()},
        "stress": {k: round(v["accuracy"], 3) for k, v in stress.items()},
        "integration": {
            k: round(v["overall"]["verified_rate"], 3) for k, v in integration.items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
