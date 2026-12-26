"""Compact prompt wrappers and data assembly for the Korean RLT-lite pilot.

The task semantics, gold state traces, balanced evaluation sets and tokenizer
implementations live in ``korean_task.py`` and ``korean_tokenization.py``.
This module adds a *telegraphic* Korean prompt style so a tiny sequence model
does not spend most of its context on repeated instruction paragraphs.  It
also assembles the fixed train / in-distribution / OOD splits used by
``train_ko_pilot.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable, Sequence

from .korean_task import (
    COLOR_OPERATIONS,
    BOX_OPERATIONS,
    KoreanTaskExample,
    build_pilot_dataset,
    encode_supervised,
    generate_balanced_eval_examples,
    SupervisedEncoding,
)
from .korean_tokenization import KoreanTokenizerBase, build_pilot_tokenizers


COMPACT_RULE_LABELS: dict[str, str] = {
    # colour_rewrite
    "다음 색으로": "다음 색",
    "이전 색으로": "이전 색",
    "빨강과 파랑을 맞바꿔": "빨강↔파랑",
    "파랑과 노랑을 맞바꿔": "파랑↔노랑",
    "빨강과 노랑을 맞바꿔": "빨강↔노랑",
    # box_move
    "모두 왼쪽으로 한 칸 밀어": "왼쪽밀기",
    "모두 오른쪽으로 한 칸 밀어": "오른쪽밀기",
    "사과와 공의 자리를 맞바꿔": "사과↔공",
    "공과 열쇠의 자리를 맞바꿔": "공↔열쇠",
    "사과와 열쇠의 자리를 맞바꿔": "사과↔열쇠",
}


def compact_prompt(example: KoreanTaskExample) -> str:
    """Return a short Korean instruction prompt that preserves all operations.

    Colour task: ``시작: <colour>``, one compact operation per comma-separated
    list item, then ``마지막 색은?``.  Box task additionally states that the
    comma-separated state is ordered left-to-right and ends with ``묻기:``.
    The operation labels are Korean words/symbols whose semantics are fixed by
    the task's generator and learned from the training split only.
    """

    labels = [COMPACT_RULE_LABELS[rule] for rule in example.operations]
    if example.benchmark == "color_rewrite":
        prompt = (
            f"시작: {example.start_state}\n"
            f"규칙: {', '.join(labels)}\n"
            "마지막 색은?\n"
        )
    elif example.benchmark == "box_move":
        if example.query is None:
            raise ValueError("box_move example must have a query position")
        prompt = (
            f"시작: {example.start_state}\n"
            "왼쪽→오른쪽 순서\n"
            f"규칙: {', '.join(labels)}\n"
            f"묻기: {example.query}\n"
        )
    else:
        raise ValueError(f"unknown benchmark: {example.benchmark!r}")
    return prompt


def to_compact_example(example: KoreanTaskExample) -> KoreanTaskExample:
    """Keep the task semantics/completion; replace only the prompt style.

    Character spans of the compact prompt are not part of this pilot's model
    evaluation, so they are emptied rather than carrying stale offsets.
    """

    prompt = compact_prompt(example)
    return replace(
        example,
        prompt=prompt,
        text=prompt + example.completion,
        word_spans=(),
        morpheme_spans=(),
    )


def _prompt_overlap(a: Iterable[KoreanTaskExample], b: Iterable[KoreanTaskExample]) -> int:
    return len({x.prompt for x in a} & {x.prompt for x in b})


@dataclass
class KoreanPilotData:
    benchmark: str
    tokenizer_kind: str
    tokenizer: KoreanTokenizerBase
    train: list[KoreanTaskExample]
    id_eval: list[KoreanTaskExample]
    ood_eval: list[KoreanTaskExample]
    train_encoded: list[SupervisedEncoding]
    id_encoded: list[SupervisedEncoding]
    ood_encoded: list[SupervisedEncoding]
    stats: dict[str, Any]


def build_korean_pilot_data(
    *,
    benchmark: str = "color_rewrite",
    tokenizer_kind: str = "bpe",
    data_seed: int = 20261226,
    train_per_length: int = 48,
    eval_per_answer: int = 16,
    bpe_vocab_size: int = 500,
    prompt_style: str = "compact",
    include_eos: bool = True,
) -> KoreanPilotData:
    """Build train + held-out ID + balanced OOD splits with one tokenizer.

    The tokenizer is fitted on the training split only.  OOD is the original
    ``PilotDataset.ood`` filtered to the selected benchmark; ID evaluation is
    a separate balanced set generated with a different seed.  Prompt overlap
    among the three splits is measured and reported in ``stats``.
    """

    if prompt_style not in ("compact", "natural"):
        raise ValueError("prompt_style must be 'compact' or 'natural'")
    dataset = build_pilot_dataset(
        seed=data_seed,
        train_per_length=train_per_length,
        eval_per_answer=eval_per_answer,
        benchmarks=(benchmark,),
    )
    train_natural = list(dataset.train)
    ood_natural = list(dataset.ood)
    id_natural = generate_balanced_eval_examples(
        benchmark,
        lengths=tuple(range(1, 9)),
        per_answer=eval_per_answer,
        seed=int(data_seed) + 1009,
        split="id",
    )
    if prompt_style == "compact":
        train = [to_compact_example(e) for e in train_natural]
        id_eval = [to_compact_example(e) for e in id_natural]
        ood_eval = [to_compact_example(e) for e in ood_natural]
    else:
        train, id_eval, ood_eval = train_natural, id_natural, ood_natural

    tokenizers = build_pilot_tokenizers(
        [e.text for e in train],
        bpe_vocab_size=bpe_vocab_size,
        bpe_min_frequency=2,
    )
    if tokenizer_kind not in tokenizers:
        raise ValueError(
            f"unknown tokenizer_kind {tokenizer_kind!r}; available={list(tokenizers)}"
        )
    tokenizer = tokenizers[tokenizer_kind]
    train_encoded = [encode_supervised(e, tokenizer, add_eos=include_eos) for e in train]
    id_encoded = [encode_supervised(e, tokenizer, add_eos=include_eos) for e in id_eval]
    ood_encoded = [encode_supervised(e, tokenizer, add_eos=include_eos) for e in ood_eval]

    def split_stats(
        examples: Sequence[KoreanTaskExample],
        encoded: Sequence[SupervisedEncoding],
    ) -> dict[str, Any]:
        by_length: dict[str, Any] = {}
        for length in sorted({e.length for e in examples}):
            subset = [e for e in examples if e.length == length]
            enc = [x for x in encoded if x.length == length]
            by_length[str(length)] = {
                "n": len(subset),
                "prompt_tokens_mean": sum(len(t.prompt_ids) for t in enc) / len(enc),
                "completion_tokens_mean": sum(len(t.completion_ids) for t in enc) / len(enc),
                "total_tokens_mean": sum(t.total_len for t in enc) / len(enc),
                "total_tokens_max": max(t.total_len for t in enc),
            }
        return {
            "n": len(examples),
            "by_length": by_length,
            "total_tokens_max": max(x.total_len for x in encoded),
            "total_tokens_mean": sum(x.total_len for x in encoded) / len(encoded),
            "prompt_tokens_mean": sum(len(x.prompt_ids) for x in encoded) / len(encoded),
            "completion_tokens_mean": sum(len(x.completion_ids) for x in encoded)
            / len(encoded),
            "answer_distribution": {
                answer: sum(e.answer == answer for e in examples)
                for answer in sorted({e.answer for e in examples})
            },
        }

    stats = {
        "benchmark": benchmark,
        "prompt_style": prompt_style,
        "tokenizer_kind": tokenizer_kind,
        "tokenizer": tokenizer.vocab_info(),
        "splits": {
            "train": split_stats(train, train_encoded),
            "id_eval": split_stats(id_eval, id_encoded),
            "ood_eval": split_stats(ood_eval, ood_encoded),
        },
        "prompt_overlap": {
            "train_id": _prompt_overlap(train, id_eval),
            "train_ood": _prompt_overlap(train, ood_eval),
            "id_ood": _prompt_overlap(id_eval, ood_eval),
            "train_id_by_length": {
                str(length): len(
                    {e.prompt for e in train if e.length == length}
                    & {e.prompt for e in id_eval if e.length == length}
                )
                for length in sorted({e.length for e in train})
            },
            "note": (
                "ID eval is freshly sampled; exact prompt collisions are possible "
                "in small length-1/2 prompt spaces. OOD prompt overlap is zero by design."
            ),
        },
        "train_lengths": sorted({e.length for e in train}),
        "ood_lengths": sorted({e.length for e in ood_eval}),
        "eval_seed": int(data_seed) + 1009,
    }
    return KoreanPilotData(
        benchmark=benchmark,
        tokenizer_kind=tokenizer_kind,
        tokenizer=tokenizer,
        train=train,
        id_eval=id_eval,
        ood_eval=ood_eval,
        train_encoded=train_encoded,
        id_encoded=id_encoded,
        ood_encoded=ood_encoded,
        stats=stats,
    )


__all__ = [
    "COMPACT_RULE_LABELS",
    "compact_prompt",
    "to_compact_example",
    "KoreanPilotData",
    "build_korean_pilot_data",
]
