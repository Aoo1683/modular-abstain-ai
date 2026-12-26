"""E4: swap Korean surface knowledge without retraining the reasoning core.

The learned cores operate on abstract state/operation ids.  This script copies
the external knowledge packs, renames Korean state nouns and thought/answer
tags, rewrites benchmark prompts accordingly, and evaluates the SAME trained
checkpoints.  It also runs a negative control where rule semantics (not surface)
are changed without retraining.
"""
from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any, Sequence

from .box_data import evaluate_box_system, load_box_benchmark
from .box_task import BoxCoreSystem, BoxKnowledgePack, load_box_knowledge
from .data import load_color_benchmark
from .evaluation import evaluate_color_system
from .knowledge import KoreanKnowledgePack, load_knowledge
from .orchestrator import HangulCoreSystem


COLOR_MAP = {"빨강": "다홍", "파랑": "쪽빛", "노랑": "금색"}
BOX_MAP = {"사과": "복숭아", "공": "주사위", "열쇠": "자물쇠"}


def _replace_text(text: str, mapping: dict[str, str]) -> str:
    out = text
    for old, new in mapping.items():
        out = out.replace(old, new)
    return out


def _replace_recursive(obj: Any, mapping: dict[str, str]) -> Any:
    if isinstance(obj, str):
        return _replace_text(obj, mapping)
    if isinstance(obj, list):
        return [_replace_recursive(v, mapping) for v in obj]
    if isinstance(obj, dict):
        return {k: _replace_recursive(v, mapping) for k, v in obj.items()}
    return obj


def _transform_example(example: Any, mapping: dict[str, str]) -> Any:
    kwargs: dict[str, Any] = {}
    for field in ("prompt", "completion", "text", "thought", "answer", "start_state", "query"):
        value = getattr(example, field, None)
        if isinstance(value, str):
            kwargs[field] = _replace_text(value, mapping)
    kwargs["operations"] = tuple(_replace_text(op, mapping) for op in example.operations)
    kwargs["state_trace"] = tuple(_replace_text(s, mapping) for s in example.state_trace)
    # The compact examples have empty spans already; clear them for textual
    # rewrites to avoid carrying stale offsets.
    if hasattr(example, "word_spans"):
        kwargs["word_spans"] = ()
        kwargs["morpheme_spans"] = ()
    return dataclasses.replace(example, **kwargs)


def _alt_color_pack(raw: dict[str, Any]) -> KoreanKnowledgePack:
    changed = _replace_recursive(copy.deepcopy(raw), COLOR_MAP)
    changed["pack_id"] = "ko_color_v1_surface_swap"
    changed["surface"] = {
        "thought_open": "<사고>", "thought_close": "</사고>", "arrow": "⇒",
        "answer_open": "<최종답>", "answer_close": "</최종답>",
    }
    changed.setdefault("provenance", {})["surface_swap"] = (
        "Korean state names renamed 빨강/파랑/노랑 → 다홍/쪽빛/금색; "
        "templates changed; transition ids untouched."
    )
    return KoreanKnowledgePack.from_dict(changed)


def _alt_box_pack(raw: dict[str, Any]) -> BoxKnowledgePack:
    changed = _replace_recursive(copy.deepcopy(raw), BOX_MAP)
    changed["pack_id"] = "ko_box_v1_surface_swap"
    changed["surface"] = {
        "thought_open": "<사고>", "thought_close": "</사고>", "arrow": "⇒",
        "answer_open": "<최종답>", "answer_close": "</최종답>",
    }
    changed.setdefault("provenance", {})["surface_swap"] = (
        "Korean object nouns renamed 사과/공/열쇠 → 복숭아/주사위/자물쇠; "
        "templates changed; transition ids untouched."
    )
    return BoxKnowledgePack.from_dict(changed)


def main() -> None:
    root = Path("results/hangul_core/e4_surface_swap")
    root.mkdir(parents=True, exist_ok=True)
    color_raw = json.loads(Path("knowledge/ko_color_v1.json").read_text(encoding="utf-8"))
    box_raw = json.loads(Path("knowledge/ko_box_v1.json").read_text(encoding="utf-8"))
    alt_color = _alt_color_pack(color_raw)
    alt_box = _alt_box_pack(box_raw)
    alt_color.save(root / "ko_color_surface_swap.json")
    alt_box.save(root / "ko_box_surface_swap.json")

    # Compact benchmark (the same 192 OOD prompts as E1/E2), rewritten with the
    # new Korean surface.  State traces are also rewritten so evaluation can
    # independently check the knowledge-derived state ids.
    color_bm = load_color_benchmark(style="compact", train_per_length=48, eval_per_answer=16)
    color_ood_alt = [_transform_example(e, COLOR_MAP) for e in color_bm.ood_eval]
    box_bm = load_box_benchmark(style="compact", train_per_length=48, eval_per_answer=16)
    box_ood_alt = [_transform_example(e, BOX_MAP) for e in box_bm.ood_eval]

    summary: dict[str, Any] = {"protocol": {}, "color": {}, "box": {}, "negative_control": {}}
    summary["protocol"] = {
        "color_map": COLOR_MAP,
        "box_map": BOX_MAP,
        "surface_old": "<생각>…</생각><답>…</답> arrow →",
        "surface_new": "<사고>…</사고><최종답>…</최종답> arrow ⇒",
        "evaluation": "same checkpoint weights, new knowledge pack / Korean prompt surface; no retraining",
        "splits": "OOD 192 prompts each (lengths 9,10,12,16 × 48)",
    }
    color_results = []
    for core in ("gru", "rlt"):
        for seed in (0, 1, 2):
            ckpt = Path(f"results/hangul_core/e1b_matched/{core}_seed{seed}.pt")
            system = HangulCoreSystem.from_checkpoint(ckpt, root / "ko_color_surface_swap.json", device="cpu")
            ev = evaluate_color_system(system, color_ood_alt)
            color_results.append({
                "core": core, "seed": seed,
                "ood_verified_rate": ev["overall"]["verified_rate"],
                "ood_answer_accuracy": ev["overall"]["answer_accuracy"],
                "ood_thought_exact": ev["overall"]["thought_exact_accuracy"],
                "ood_state_token_accuracy": ev["overall"]["state_token_accuracy"],
            })
    summary["color"] = {
        "n_runs": len(color_results),
        "runs": color_results,
        "all_verified": all(r["ood_verified_rate"] == 1.0 for r in color_results),
    }
    box_results = []
    for core in ("gru", "rlt"):
        for seed in (0, 1, 2):
            ckpt = Path(f"results/hangul_core/e2b_box_matched/{core}_seed{seed}.pt")
            system = BoxCoreSystem.from_checkpoint(ckpt, root / "ko_box_surface_swap.json", device="cpu")
            ev = evaluate_box_system(system, box_ood_alt)
            box_results.append({
                "core": core, "seed": seed,
                "ood_verified_rate": ev["overall"]["verified_rate"],
                "ood_answer_accuracy": ev["overall"]["answer_accuracy"],
                "ood_thought_exact": ev["overall"]["thought_exact_accuracy"],
                "ood_state_token_accuracy": ev["overall"]["state_token_accuracy"],
            })
    summary["box"] = {
        "n_runs": len(box_results),
        "runs": box_results,
        "all_verified": all(r["ood_verified_rate"] == 1.0 for r in box_results),
    }

    # Negative control: semantic transition tables shifted (+1 mod 3) while
    # leaving Korean surface prompts and core weights untouched. The original
    # core did not learn the altered rules, so the independent verifier should
    # reject essentially every completion.
    neg_raw = copy.deepcopy(color_raw)
    neg_raw["pack_id"] = "ko_color_semantics_changed_negative_control"
    for op in neg_raw["operations"]:
        op["transition"] = [int((v + 1) % 3) for v in op["transition"]]
    neg = KoreanKnowledgePack.from_dict(neg_raw)
    system = HangulCoreSystem.from_checkpoint(
        Path("results/hangul_core/e1b_matched/gru_seed0.pt"), device="cpu"
    )
    # Use the original weights/core but verify against changed knowledge.
    system.knowledge = neg
    system.verifier.__init__(neg)
    original_examples = color_bm.ood_eval
    answers = system.answer_batch([e.prompt for e in original_examples])
    summary["negative_control"] = {
        "description": "all colour-rewrite transitions shifted +1 mod 3 in knowledge pack; core weights unchanged",
        "verified_rate": sum(float(a.ok) for a in answers) / len(answers),
        "n": len(answers),
        "expected": "near zero; shows learned core does not silently follow edited semantic rules and verifier is independent",
    }
    (root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "color": summary["color"]["all_verified"], "box": summary["box"]["all_verified"],
        "negative_verified": summary["negative_control"]["verified_rate"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
