"""E11: learned Korean surface parser for the number_mod10 task."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch

from .box_task import load_box_knowledge
from .cores import build_core
from .evaluate_helpers import evaluate_parser_against_benchmark
from .knowledge import load_knowledge
from .learned_parser import (
    LearnedKoreanPromptParser,
    LearnedNumberKnowledgeProxy,
    build_char_vocab,
    extract_prompt_slots,
)
from .number_data import load_number_benchmark
from .orchestrator import HangulCoreSystem
from .realizer import KoreanTraceRealizer
from .train_learned_parser import _evaluate_classifier, train_classifier
from .verifier import KoreanTraceVerifier


def _collect_number_pairs(number_k):
    pairs = {"number_start": [], "number_ops": []}
    for style in ("natural", "compact"):
        bm = load_number_benchmark(style=style)
        for e in bm.train:
            slots = extract_prompt_slots(e.prompt, "number_mod10")
            assert len(slots.operation_phrases) == e.length
            pairs["number_start"].append((slots.start_phrase, number_k.state_id(e.start_state)))
            for phrase, op in zip(slots.operation_phrases, e.operations):
                pairs["number_ops"].append((phrase, number_k.operation_id(op)))
    return pairs


def _complete_parse(parser, bm, knowledge) -> dict[str, Any]:
    counts = {"n": 0, "start": 0, "ops": 0, "all": 0}
    for e in bm.id_eval + bm.ood_eval:
        p = parser.parse_number_prompt(e.prompt)
        start_ok = p.start_state_id == knowledge.state_id(e.start_state)
        ops_ok = p.operation_ids == tuple(knowledge.operation_id(op) for op in e.operations)
        counts["n"] += 1
        counts["start"] += int(start_ok)
        counts["ops"] += int(ops_ok)
        counts["all"] += int(start_ok and ops_ok)
    return {k: (v if k == "n" else v / counts["n"]) for k, v in counts.items()}


def _load_core_system(ckpt: Path, proxy, device="cpu"):
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    core = build_core(
        cfg["core_type"], int(cfg["n_states"]), int(cfg["n_operations"]),
        **dict(cfg.get("model_kwargs", {})),
    )
    core.load_state_dict(payload["state_dict"], strict=True)
    return HangulCoreSystem(proxy, core, device=device)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-dir", type=Path, default=Path("results/hangul_core/e11_number_parser_seed0"))
    args = p.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    color_k = load_knowledge("knowledge/ko_color_v1.json")
    box_k = load_box_knowledge("knowledge/ko_box_v1.json")
    number_k = load_knowledge("knowledge/ko_number_v1.json")
    bms = {style: load_number_benchmark(style=style) for style in ("natural", "compact")}
    pairs = _collect_number_pairs(number_k)
    vocab = build_char_vocab([p[0] for group in pairs.values() for p in group])
    parser_model = LearnedKoreanPromptParser(
        color_k, box_k, number_knowledge=number_k, vocab=vocab, device=args.device
    )
    training: dict[str, Any] = {}
    for idx, name in enumerate(("number_start", "number_ops")):
        print(f"[train number parser] {name} n_pairs={len(pairs[name])} steps={args.steps}", flush=True)
        training[name] = train_classifier(
            parser_model.models[name], pairs[name], vocab,
            steps=args.steps, batch_size=args.batch_size, lr=args.lr,
            seed=args.seed + 17 * idx, device=str(args.device),
        )
        print(f"[train number parser] {name} train_acc={training[name]['train_accuracy']:.4f}", flush=True)
    parser_model.save(args.out_dir / "learned_parser.pt")
    parse_eval = {style: _complete_parse(parser_model, bm, number_k) for style, bm in bms.items()}

    proxy = LearnedNumberKnowledgeProxy(number_k, parser_model)
    integration = {}
    for name, ckpt in (
        ("gru_seed0", Path("results/hangul_core/e9_number/gru_seed0.pt")),
        ("rlt_long6000_seed0", Path("results/hangul_core/e9_number_long6000/rlt_seed0_long6000.pt")),
    ):
        system = _load_core_system(ckpt, proxy)
        for style, bm in bms.items():
            integration[f"number_{style}_{name}"] = evaluate_parser_against_benchmark(
                system, bm.ood_eval, proxy
            )

    trained_params = int(sum(
        p.numel() for head in ("number_start", "number_ops")
        for p in parser_model.models[head].parameters()
    ))
    summary = {
        "experiment": "hangul_core_e11_number_learned_parser",
        "config": vars(args) | {"out_dir": str(args.out_dir)},
        "vocab_size": len(vocab),
        "trained_number_head_parameters": trained_params,
        "total_parser_parameters": parser_model.n_parameters,
        "training": training,
        "complete_prompt_parse": parse_eval,
        "integration_ood": integration,
        "note": "number heads trained on number train prompts only; other heads in the parser file are untrained/not used for this task.",
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {args.out_dir / 'summary.json'}")
    print(json.dumps({
        "parse": {k: round(v["all"], 3) for k, v in parse_eval.items()},
        "integration": {k: round(v["overall"]["verified_rate"], 3) for k, v in integration.items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
