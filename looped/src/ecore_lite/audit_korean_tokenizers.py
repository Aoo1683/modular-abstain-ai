"""Measure the three Korean tokenizer families on train-only-fitted corpora.

Outputs both (1) natural-prompt task text with word/morpheme boundary spans,
and (2) the compact prompt text actually used by the RLT-lite pilot.  No
evaluation/OOD text is used to fit any tokenizer or vocabulary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from .korean_pilot import build_korean_pilot_data, to_compact_example
from .korean_task import (
    OOV_STRESS_TEXTS,
    SupervisedEncoding,
    build_pilot_dataset,
    encode_supervised,
)
from .korean_tokenization import (
    build_pilot_tokenizers,
    evaluate_tokenizers,
    token_length_stats,
)


def _stratified_subset(examples, *, per_length: int) -> list[Any]:
    chosen = []
    for benchmark in sorted({e.benchmark for e in examples}):
        for split in sorted({e.split for e in examples if e.benchmark == benchmark}):
            for length in sorted(
                {e.length for e in examples if e.benchmark == benchmark and e.split == split}
            ):
                rows = [
                    e
                    for e in examples
                    if e.benchmark == benchmark
                    and e.split == split
                    and e.length == length
                ]
                chosen.extend(rows[:per_length])
    return chosen


def _compact_stats(
    tokenizers: dict[str, Any], data
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for kind, tokenizer in tokenizers.items():
        splits: dict[str, Any] = {}
        for split, examples in (
            ("train", data.train),
            ("id_eval", data.id_eval),
            ("ood_eval", data.ood_eval),
        ):
            enc: list[SupervisedEncoding] = [
                encode_supervised(e, tokenizer, add_eos=True) for e in examples
            ]
            by_length = {}
            for length in sorted({e.length for e in examples}):
                group = [x for x in enc if x.length == length]
                by_length[str(length)] = {
                    "n": len(group),
                    "prompt_tokens_mean": sum(len(x.prompt_ids) for x in group) / len(group),
                    "completion_tokens_mean": sum(len(x.completion_ids) for x in group)
                    / len(group),
                    "total_tokens_mean": sum(x.total_len for x in group) / len(group),
                    "total_tokens_max": max(x.total_len for x in group),
                }
            splits[split] = {
                "n": len(examples),
                "total_tokens_mean": sum(x.total_len for x in enc) / len(enc),
                "total_tokens_max": max(x.total_len for x in enc),
                "prompt_tokens_mean": sum(len(x.prompt_ids) for x in enc) / len(enc),
                "completion_tokens_mean": sum(len(x.completion_ids) for x in enc)
                / len(enc),
                "by_length": by_length,
            }
        result[kind] = {
            "vocab_info": tokenizer.vocab_info(),
            "splits": splits,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=Path("results/rlt_ko_pilot/tokenizer_comparison.json")
    )
    parser.add_argument("--bpe-vocab-size", type=int, default=800)
    parser.add_argument("--boundary-per-length", type=int, default=3)
    args = parser.parse_args()

    # (1) Natural prompt corpus: directly supports the subagent's word and
    # morpheme spans.  This is the primary causal-tokenizer comparison table.
    natural = build_pilot_dataset()
    natural_tokenizers = build_pilot_tokenizers(
        natural.train_texts(), bpe_vocab_size=args.bpe_vocab_size, include_bpe_char=True
    )
    boundary_examples = _stratified_subset(
        list(natural.train) + list(natural.ood), per_length=args.boundary_per_length
    )
    boundary_eval = evaluate_tokenizers(
        natural_tokenizers,
        boundary_examples,
        stress_texts=OOV_STRESS_TEXTS,
    )
    natural_stats = {}
    for kind, tokenizer in natural_tokenizers.items():
        natural_stats[kind] = {
            "vocab_info": tokenizer.vocab_info(),
            "train": token_length_stats(tokenizer, natural.train_texts()),
            "ood": token_length_stats(tokenizer, natural.ood_texts()),
        }

    # (2) Compact colour pilot: exact token-length budget used for training.
    compact_data = build_korean_pilot_data(
        benchmark="color_rewrite",
        tokenizer_kind="bpe",
        train_per_length=48,
        eval_per_answer=16,
        bpe_vocab_size=500,
    )
    compact_tokenizers = build_pilot_tokenizers(
        [e.text for e in compact_data.train],
        bpe_vocab_size=500,
        include_bpe_char=False,
    )
    compact_stats = _compact_stats(compact_tokenizers, compact_data)
    compact_stats["scale_context"] = {
        "syllable_vs_jamo_total_tokens": (
            compact_stats["syllable"]["splits"]["train"]["total_tokens_mean"]
            / compact_stats["jamo"]["splits"]["train"]["total_tokens_mean"]
        ),
        "syllable_vs_bpe_total_tokens": (
            compact_stats["syllable"]["splits"]["train"]["total_tokens_mean"]
            / compact_stats["bpe"]["splits"]["train"]["total_tokens_mean"]
        ),
    }

    result = {
        "protocol": {
            "natural_fit": "all natural train texts (both benchmarks), 735 examples; no OOD text used",
            "compact_fit": "compact colour train texts only (351 examples); no ID/OOD eval text used",
            "boundary_eval": "stratified natural train+OOD text with gold template word/morpheme spans",
            "boundary_examples": len(boundary_examples),
            "boundary_per_length": args.boundary_per_length,
        },
        "natural_corpus": natural_stats,
        "natural_boundary_metrics": boundary_eval,
        "compact_colour_corpus": compact_stats,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {args.out}")
    for kind in natural_tokenizers:
        n = natural_stats[kind]
        b = boundary_eval[kind]
        print(
            kind,
            "vocab",
            n["vocab_info"]["vocab_size"],
            "natural_train_mean",
            round(n["train"]["tokens_mean"], 2),
            "natural_ood_mean",
            round(n["ood"]["tokens_mean"], 2),
            "word_f1",
            round(b["boundaries"]["word"]["f1"], 3),
            "morph_f1",
            round(b["boundaries"]["morpheme"]["f1"], 3),
            "roundtrip",
            round(b["overall"]["roundtrip_rate"], 3),
            "unseen_rate",
            round(b["overall"]["unseen_token_rate"], 4),
        )
    for kind in ("syllable", "jamo", "bpe"):
        c = compact_stats[kind]["splits"]
        print(
            "compact",
            kind,
            "train_mean",
            round(c["train"]["total_tokens_mean"], 2),
            "ood_mean",
            round(c["ood_eval"]["total_tokens_mean"], 2),
            "ood_max",
            c["ood_eval"]["total_tokens_max"],
        )


if __name__ == "__main__":
    main()
