"""Korean synthetic state-tracking micro-benchmarks for the Phase-2 pilot.

Two tasks share one prompt/completion protocol:

* ``color_rewrite`` -- a single colour state (빨강/파랑/노랑).  Each Korean
  instruction is a state-dependent rewrite; all five instructions are
  permutations of the three colours.
* ``box_move`` -- a permutation of three objects (사과/공/열쇠) over three
  positions (왼쪽/가운데/오른쪽).  Instructions rotate all objects or swap
  the positions of two named objects.  The answer is the object at a queried
  position.

``length`` is always the **number of operations**, not a character count:
train lengths are 1..8 and OOD lengths are 9, 10, 12, 16.  The protocol is::

    prompt        natural-language Korean instructions (length lines)
    completion    <생각>state0→state1→...→stateL</생각><답>answer</답>

The thought exposes the start state and the state after every operation (so
length L has L+1 states); the answer repeats the final colour, or for the
box task the object at the queried position.  ``parse_completion`` and
``verify_completion`` check the generated string.

The module contains data, verification and loss-mask/collator helpers only.
No model or training loop is defined here.  Everything runs on CPU.
"""
from __future__ import annotations

import hashlib
import itertools
import random
import re
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, Sequence

import torch

from .korean_tokenization import (
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    KoreanTokenizerBase,
)

# ---------------------------------------------------------------------------
# Protocol constants and task alphabets
# ---------------------------------------------------------------------------
THOUGHT_OPEN = "<생각>"
THOUGHT_CLOSE = "</생각>"
ANSWER_OPEN = "<답>"
ANSWER_CLOSE = "</답>"
ARROW = "\u2192"  # →
_MORPH = "|"  # annotation-only morpheme separator, never present in task text

TRAIN_LENGTHS: tuple[int, ...] = tuple(range(1, 9))  # 1..8
OOD_LENGTHS: tuple[int, ...] = (9, 10, 12, 16)
DEFAULT_SEED = 20261226
BENCHMARKS: tuple[str, ...] = ("color_rewrite", "box_move")
THEORETICAL_CHANCE_ACCURACY = 1.0 / 3.0

IGNORE_INDEX = -100

# (a) Colour rewriting ------------------------------------------------------
COLORS: tuple[str, str, str] = ("빨강", "파랑", "노랑")
# Each rule maps current-colour index -> next-colour index:
#   index: 0=빨강, 1=파랑, 2=노랑
COLOR_RULES: dict[str, tuple[int, int, int]] = {
    "다음 색으로": (1, 2, 0),  # 빨강→파랑, 파랑→노랑, 노랑→빨강
    "이전 색으로": (2, 0, 1),  # 빨강→노랑, 파랑→빨강, 노랑→파랑
    "빨강과 파랑을 맞바꿔": (1, 0, 2),  # red <-> blue, yellow fixed
    "파랑과 노랑을 맞바꿔": (0, 2, 1),  # blue <-> yellow, red fixed
    "빨강과 노랑을 맞바꿔": (2, 1, 0),  # red <-> yellow, blue fixed
}
COLOR_OPERATIONS: tuple[str, ...] = tuple(COLOR_RULES)
COLOR_INVERSE_RULES: dict[str, tuple[int, int, int]] = {
    rule: tuple(mapping.index(next_state) for next_state in range(3))
    for rule, mapping in COLOR_RULES.items()
}

_COLOR_RULE_WORDS: dict[str, tuple[str, ...]] = {
    "다음 색으로": ("다음", "색|으로."),
    "이전 색으로": ("이전", "색|으로."),
    "빨강과 파랑을 맞바꿔": ("빨강|과", "파랑|을", "맞바꿔."),
    "파랑과 노랑을 맞바꿔": ("파랑|과", "노랑|을", "맞바꿔."),
    "빨강과 노랑을 맞바꿔": ("빨강|과", "노랑|을", "맞바꿔."),
}

# (b) Box / object moving ---------------------------------------------------
OBJECTS: tuple[str, str, str] = ("사과", "공", "열쇠")
POSITIONS: tuple[str, str, str] = ("왼쪽", "가운데", "오른쪽")
_BOX_LEFT = "모두 왼쪽으로 한 칸 밀어"
_BOX_RIGHT = "모두 오른쪽으로 한 칸 밀어"
_BOX_SWAPS: dict[str, tuple[str, str]] = {
    "사과와 공의 자리를 맞바꿔": ("사과", "공"),
    "공과 열쇠의 자리를 맞바꿔": ("공", "열쇠"),
    "사과와 열쇠의 자리를 맞바꿔": ("사과", "열쇠"),
}
BOX_OPERATIONS: tuple[str, ...] = (
    _BOX_LEFT,
    _BOX_RIGHT,
    "사과와 공의 자리를 맞바꿔",
    "공과 열쇠의 자리를 맞바꿔",
    "사과와 열쇠의 자리를 맞바꿔",
)
_BOX_RULE_WORDS: dict[str, tuple[str, ...]] = {
    _BOX_LEFT: ("모두", "왼쪽|으로", "한", "칸", "밀|어."),
    _BOX_RIGHT: ("모두", "오른쪽|으로", "한", "칸", "밀|어."),
    "사과와 공의 자리를 맞바꿔": ("사과|와", "공|의", "자리|를", "맞바꿔."),
    "공과 열쇠의 자리를 맞바꿔": ("공|과", "열쇠|의", "자리|를", "맞바꿔."),
    "사과와 열쇠의 자리를 맞바꿔": ("사과|와", "열쇠|의", "자리|를", "맞바꿔."),
}
_BOX_ALL_STATES: tuple[tuple[str, str, str], ...] = tuple(
    (first, second, third)
    for first, second, third in itertools.permutations(OBJECTS)
)
# Subject particle allomorph after each object (사과가 / 공이 / 열쇠가).
_OBJECT_SUBJECT_PARTICLE: dict[str, str] = {"사과": "가", "공": "이", "열쇠": "가"}

# Strings deliberately containing syllables/characters outside the closed
# pilot lexicon.  They are only for measuring OOV/unseen-token risk, never for
# tokenizer fitting or model evaluation.
OOV_STRESS_TEXTS: tuple[str, ...] = (
    "뷁쀍훟 햇볕",
    "0123456789 #$%&@",
    "Latin words and emoji 🌞",
    "새로운 고유어: 뫄봐",
)


# ---------------------------------------------------------------------------
# Operation semantics
# ---------------------------------------------------------------------------
def apply_color_rule(color: str, rule: str) -> str:
    """Apply one colour rewrite, e.g. ``apply_color_rule("빨강", "다음 색으로")``."""

    if rule not in COLOR_RULES:
        raise ValueError(f"unknown colour rule: {rule!r}")
    try:
        index = COLORS.index(color)
    except ValueError as exc:
        raise ValueError(f"unknown colour: {color!r}") from exc
    return COLORS[COLOR_RULES[rule][index]]


def apply_box_rule(
    state: Sequence[str], rule: str
) -> tuple[str, str, str]:
    """Apply one box instruction to a ``(left, centre, right)`` state tuple.

    "왼쪽으로 한 칸 밀어" moves every object one slot left; the object that
    falls off the left edge wraps around to the right edge (and vice versa).
    """

    current = tuple(state)
    if len(current) != 3 or sorted(map(str, current)) != sorted(OBJECTS):
        raise ValueError(f"state must be a permutation of {OBJECTS}: {state!r}")
    if rule == _BOX_LEFT:
        return (current[1], current[2], current[0])
    if rule == _BOX_RIGHT:
        return (current[2], current[0], current[1])
    pair = _BOX_SWAPS.get(rule)
    if pair is None:
        raise ValueError(f"unknown box rule: {rule!r}")
    first, second = pair
    first_index = current.index(first)
    second_index = current.index(second)
    swapped = list(current)
    swapped[first_index], swapped[second_index] = (
        swapped[second_index],
        swapped[first_index],
    )
    return (swapped[0], swapped[1], swapped[2])


def _color_initial_for_final(final_color: str, operations: Sequence[str]) -> str:
    """Unique starting colour whose result after ``operations`` is ``final_color``."""

    state_index = COLORS.index(final_color)
    for rule in reversed(tuple(operations)):
        state_index = COLOR_INVERSE_RULES[rule][state_index]
    return COLORS[state_index]


def _box_final_state(
    initial_state: Sequence[str], operations: Sequence[str]
) -> tuple[str, str, str]:
    state = tuple(initial_state)
    for rule in operations:
        state = apply_box_rule(state, rule)
    return state  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Gold text rendering with pilot word / morpheme span annotations
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Rendered:
    text: str
    word_spans: tuple[tuple[int, int], ...]
    morpheme_spans: tuple[tuple[int, int], ...]


def _render_paragraphs(paragraphs: Sequence[Sequence[str]]) -> _Rendered:
    """Join annotated words.  ``"|"`` inside a word marks a morpheme boundary.

    Words in a paragraph are joined by a space, paragraphs by a newline.  The
    returned spans refer to the assembled text.  The morpheme segmentation is
    a transparent template-level gold segmentation (particles/endings and
    punctuation split off for measurement); it is not a general morphological
    analyser and should not be read as one.
    """

    parts: list[str] = []
    position = 0
    word_spans: list[tuple[int, int]] = []
    morpheme_spans: list[tuple[int, int]] = []
    for paragraph_index, paragraph in enumerate(paragraphs):
        if paragraph_index:
            parts.append("\n")
            position += 1
        for word_index, annotated_word in enumerate(paragraph):
            if word_index:
                parts.append(" ")
                position += 1
            word_start = position
            segments = annotated_word.split(_MORPH)
            if any(segment == "" for segment in segments):
                raise ValueError(f"empty morpheme segment in {annotated_word!r}")
            for segment in segments:
                parts.append(segment)
                morpheme_spans.append((position, position + len(segment)))
                position += len(segment)
            word_spans.append((word_start, position))
    text = "".join(parts)
    if position != len(text):
        raise AssertionError("span builder lost track of text length")
    return _Rendered(text, tuple(word_spans), tuple(morpheme_spans))


def _color_prompt_paragraphs(
    start_color: str, operations: Sequence[str]
) -> list[tuple[str, ...]]:
    return [
        ("시작", "색|은", f"{start_color}|이야."),
        ("아래", "규칙|을", "위|에서|부터", "차례|대로", "적용|해."),
        *[_COLOR_RULE_WORDS[rule] for rule in operations],
        ("마지막", "색|은", "뭐|야?"),
    ]


def _box_prompt_paragraphs(
    start_state: Sequence[str], operations: Sequence[str], query: str
) -> list[tuple[str, ...]]:
    if query not in POSITIONS:
        raise ValueError(f"unknown query position: {query!r}")
    initial_words: list[str] = ["처음|에는"]
    for index, position in enumerate(POSITIONS):
        initial_words.append(f"{position}|에")
        if index < 2:
            initial_words.append(f"{start_state[index]}|,")
        else:
            obj = start_state[index]
            initial_words.append(f"{obj}|{_OBJECT_SUBJECT_PARTICLE[obj]}")
    initial_words.append("있|어.")
    return [
        (
            "왼쪽|,",
            "가운데|,",
            "오른쪽",
            "세",
            "자리|에",
            "사과|,",
            "공|,",
            "열쇠|가",
            "하나|씩",
            "있|어.",
        ),
        tuple(initial_words),
        ("아래", "규칙|을", "위|에서|부터", "차례|대로", "적용|해."),
        *[_BOX_RULE_WORDS[rule] for rule in operations],
        ("마지막|으로", f"{query}|에", "있|는", "물건|은", "뭐|야?"),
    ]


def _completion_markup(trace: Sequence[str], answer: str) -> str:
    pieces: list[str] = [THOUGHT_OPEN]
    for index, state in enumerate(trace):
        if index:
            pieces.append(ARROW)
        for object_index, piece in enumerate(state.split(",")):
            if object_index:
                pieces.append(",")
            pieces.append(piece)
    pieces.extend([THOUGHT_CLOSE, ANSWER_OPEN, answer, ANSWER_CLOSE])
    return _MORPH.join(pieces)


# ---------------------------------------------------------------------------
# Example record
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KoreanTaskExample:
    """One prompt / target-completion example plus gold internal states.

    ``text == prompt + completion``.  ``word_spans`` / ``morpheme_spans`` are
    character spans in ``text`` and cover both the prompt and completion.
    ``state_trace`` has length ``length + 1`` (the start state followed by the
    state after each instruction).  ``operations`` holds the instruction text
    without the trailing period; ``query`` is the queried position for
    ``box_move`` and ``None`` for ``color_rewrite``.
    """

    id: str
    benchmark: str
    split: str
    length: int
    prompt: str
    completion: str
    text: str
    thought: str
    answer: str
    start_state: str
    state_trace: tuple[str, ...]
    operations: tuple[str, ...]
    query: str | None
    word_spans: tuple[tuple[int, int], ...]
    morpheme_spans: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if self.text != self.prompt + self.completion:
            raise ValueError("text must equal prompt + completion")
        if len(self.operations) != self.length:
            raise ValueError("length must equal the number of operations")
        if len(self.state_trace) != self.length + 1:
            raise ValueError("state_trace must contain start + one state per step")
        if self.state_trace[0] != self.start_state:
            raise ValueError("state_trace must start with start_state")
        if self.thought != ARROW.join(self.state_trace):
            raise ValueError("thought must be the arrow-joined state_trace")
        expected_completion = (
            THOUGHT_OPEN
            + self.thought
            + THOUGHT_CLOSE
            + ANSWER_OPEN
            + self.answer
            + ANSWER_CLOSE
        )
        if self.completion != expected_completion:
            raise ValueError("completion does not follow the pilot format")
        for spans in (self.word_spans, self.morpheme_spans):
            for start, end in spans:
                if start < 0 or end < start or end > len(self.text):
                    raise ValueError(f"invalid span {(start, end)} in {self.id}")

    @property
    def prompt_char_len(self) -> int:
        return len(self.prompt)

    @property
    def target_completion(self) -> str:
        return self.completion

    @property
    def completion_start(self) -> int:
        return len(self.prompt)


def _example_id(split: str, benchmark: str, length: int, index: int) -> str:
    return f"{split}/{benchmark}/L{int(length):02d}/{int(index):03d}"


def _make_example(
    *,
    benchmark: str,
    split: str,
    length: int,
    index: int,
    prompt_paragraphs: Sequence[Sequence[str]],
    trace: Sequence[str],
    answer: str,
    operations: Sequence[str],
    query: str | None,
) -> KoreanTaskExample:
    prompt_render = _render_paragraphs(prompt_paragraphs)
    prompt = prompt_render.text + "\n"
    thought = ARROW.join(trace)
    completion_render = _render_paragraphs([(_completion_markup(trace, answer),)])
    completion = completion_render.text
    offset = len(prompt)
    word_spans = prompt_render.word_spans + tuple(
        (start + offset, end + offset)
        for start, end in completion_render.word_spans
    )
    morpheme_spans = prompt_render.morpheme_spans + tuple(
        (start + offset, end + offset)
        for start, end in completion_render.morpheme_spans
    )
    return KoreanTaskExample(
        id=_example_id(split, benchmark, length, index),
        benchmark=benchmark,
        split=split,
        length=int(length),
        prompt=prompt,
        completion=completion,
        text=prompt + completion,
        thought=thought,
        answer=answer,
        start_state=trace[0],
        state_trace=tuple(trace),
        operations=tuple(operations),
        query=query,
        word_spans=word_spans,
        morpheme_spans=morpheme_spans,
    )


def _build_color_example(
    *,
    split: str,
    length: int,
    index: int,
    start_color: str,
    operations: Sequence[str],
) -> KoreanTaskExample:
    state = start_color
    trace = [state]
    for rule in operations:
        state = apply_color_rule(state, rule)
        trace.append(state)
    return _make_example(
        benchmark="color_rewrite",
        split=split,
        length=length,
        index=index,
        prompt_paragraphs=_color_prompt_paragraphs(start_color, operations),
        trace=trace,
        answer=trace[-1],
        operations=operations,
        query=None,
    )


def _build_box_example(
    *,
    split: str,
    length: int,
    index: int,
    start_state: Sequence[str],
    operations: Sequence[str],
    query: str,
) -> KoreanTaskExample:
    state = tuple(start_state)
    trace_states: list[tuple[str, str, str]] = [state]  # type: ignore[list-item]
    for rule in operations:
        state = apply_box_rule(state, rule)
        trace_states.append(state)
    trace = tuple(",".join(item) for item in trace_states)
    query_index = POSITIONS.index(query)
    answer = trace_states[-1][query_index]
    return _make_example(
        benchmark="box_move",
        split=split,
        length=length,
        index=index,
        prompt_paragraphs=_box_prompt_paragraphs(start_state, operations, query),
        trace=trace,
        answer=answer,
        operations=operations,
        query=query,
    )


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------
def _validate_lengths(lengths: Sequence[int]) -> tuple[int, ...]:
    result = tuple(int(length) for length in lengths)
    if not result or any(length < 1 for length in result):
        raise ValueError("lengths must be a non-empty sequence of positive integers")
    return result


def generate_train_examples(
    benchmark: str,
    *,
    lengths: Sequence[int] = TRAIN_LENGTHS,
    n_per_length: int = 48,
    seed: int = 0,
) -> list[KoreanTaskExample]:
    """Generate unique training examples with natural (unbalanced) starts.

    For each operation count ``length`` the start state (and, for box_move,
    the query position) and operation sequence are sampled i.i.d. uniformly.
    Duplicate prompts within a length are rejected, so tiny lengths can yield
    fewer than ``n_per_length`` examples (e.g. length 1 has only 15 unique
    colour-rewrite prompts).
    """

    if benchmark not in BENCHMARKS:
        raise ValueError(f"unknown benchmark: {benchmark!r}")
    lengths = _validate_lengths(lengths)
    n_per_length = int(n_per_length)
    if n_per_length < 1:
        raise ValueError("n_per_length must be >= 1")
    rng = random.Random(int(seed))
    result: list[KoreanTaskExample] = []

    for length in lengths:
        items: list[KoreanTaskExample] = []
        seen: set[Any] = set()
        attempts = 0
        max_attempts = max(500, n_per_length * 200)
        while len(items) < n_per_length and attempts < max_attempts:
            attempts += 1
            if benchmark == "color_rewrite":
                start_color = rng.choice(COLORS)
                operations = tuple(
                    rng.choice(COLOR_OPERATIONS) for _ in range(length)
                )
                key: Any = (start_color, operations)
                if key in seen:
                    continue
                seen.add(key)
                example = _build_color_example(
                    split="train",
                    length=length,
                    index=len(items),
                    start_color=start_color,
                    operations=operations,
                )
            else:
                initial_state = rng.choice(_BOX_ALL_STATES)
                operations = tuple(
                    rng.choice(BOX_OPERATIONS) for _ in range(length)
                )
                query = rng.choice(POSITIONS)
                key = (initial_state, operations, query)
                if key in seen:
                    continue
                seen.add(key)
                example = _build_box_example(
                    split="train",
                    length=length,
                    index=len(items),
                    start_state=initial_state,
                    operations=operations,
                    query=query,
                )
            items.append(example)
        result.extend(items)
    return result


def generate_balanced_eval_examples(
    benchmark: str,
    *,
    lengths: Sequence[int] = OOD_LENGTHS,
    per_answer: int = 16,
    seed: int = 0,
    split: str = "ood",
) -> list[KoreanTaskExample]:
    """Generate evaluation examples with EXACTLY equal gold answer counts.

    For every requested operation count there are ``m`` examples for each of
    the three possible answers (``m == per_answer`` unless a tiny length runs
    out of unique prompts, e.g. colour-rewrite length 1 has 5 per answer).
    Operation sequences are i.i.d. uniform; the start state is then chosen so
    that the requested gold answer results.  This is possible because every
    operation is a bijection on the state space.  Consequently answer-only /
    count-only guessing has chance accuracy exactly 1/3 on these sets.
    """

    if benchmark not in BENCHMARKS:
        raise ValueError(f"unknown benchmark: {benchmark!r}")
    lengths = _validate_lengths(lengths)
    per_answer = int(per_answer)
    if per_answer < 1:
        raise ValueError("per_answer must be >= 1")
    rng = random.Random(int(seed))
    result: list[KoreanTaskExample] = []
    answers = COLORS if benchmark == "color_rewrite" else OBJECTS

    for length in lengths:
        groups: dict[str, list[KoreanTaskExample]] = {
            answer: [] for answer in answers
        }
        seen: dict[str, set[Any]] = {answer: set() for answer in answers}
        for target in answers:
            attempts = 0
            max_attempts = max(500, per_answer * 200)
            while len(groups[target]) < per_answer and attempts < max_attempts:
                attempts += 1
                if benchmark == "color_rewrite":
                    operations = tuple(
                        rng.choice(COLOR_OPERATIONS) for _ in range(length)
                    )
                    # Given the target final colour and the operation sequence,
                    # the start colour is unique; the prompt is determined by
                    # (start colour, operations), so dedupe on operations.
                    if operations in seen[target]:
                        continue
                    seen[target].add(operations)
                    start_color = _color_initial_for_final(target, operations)
                    example = _build_color_example(
                        split=split,
                        length=length,
                        index=len(groups[target]),
                        start_color=start_color,
                        operations=operations,
                    )
                else:
                    operations = tuple(
                        rng.choice(BOX_OPERATIONS) for _ in range(length)
                    )
                    query = rng.choice(POSITIONS)
                    query_index = POSITIONS.index(query)
                    preimages = [
                        state
                        for state in _BOX_ALL_STATES
                        if _box_final_state(state, operations)[query_index] == target
                    ]
                    if not preimages:
                        raise AssertionError("a permutation must have a preimage")
                    initial_state = rng.choice(preimages)
                    key: Any = (operations, query, initial_state)
                    if key in seen[target]:
                        continue
                    seen[target].add(key)
                    example = _build_box_example(
                        split=split,
                        length=length,
                        index=len(groups[target]),
                        start_state=initial_state,
                        operations=operations,
                        query=query,
                    )
                groups[target].append(example)

        per_target = min(len(group) for group in groups.values())
        ordered: list[KoreanTaskExample] = []
        for rank in range(per_target):
            for target in answers:
                ordered.append(groups[target][rank])
        rng.shuffle(ordered)
        for index, example in enumerate(ordered):
            result.append(
                replace(example, id=_example_id(split, benchmark, length, index))
            )
    return result


@dataclass(frozen=True)
class PilotDataset:
    """Train (lengths 1..8) and balanced OOD (lengths 9,10,12,16) examples."""

    train: tuple[KoreanTaskExample, ...]
    ood: tuple[KoreanTaskExample, ...]
    seed: int = DEFAULT_SEED
    train_per_length: int = 48
    eval_per_answer: int = 16

    @property
    def examples(self) -> tuple[KoreanTaskExample, ...]:
        return self.train + self.ood

    def train_texts(self) -> tuple[str, ...]:
        return tuple(example.text for example in self.train)

    def ood_texts(self) -> tuple[str, ...]:
        return tuple(example.text for example in self.ood)

    def filter(
        self,
        *,
        split: str | None = None,
        benchmark: str | None = None,
        length: int | None = None,
    ) -> list[KoreanTaskExample]:
        selected: list[KoreanTaskExample] = []
        for example in self.examples:
            if split is not None and example.split != split:
                continue
            if benchmark is not None and example.benchmark != benchmark:
                continue
            if length is not None and example.length != int(length):
                continue
            selected.append(example)
        return selected


def _derive_seed(seed: int, *parts: Any) -> int:
    payload = "|".join([str(seed), *(str(part) for part in parts)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def build_pilot_dataset(
    *,
    seed: int = DEFAULT_SEED,
    train_per_length: int = 48,
    eval_per_answer: int = 16,
    train_lengths: Sequence[int] = TRAIN_LENGTHS,
    ood_lengths: Sequence[int] = OOD_LENGTHS,
    benchmarks: Sequence[str] = BENCHMARKS,
) -> PilotDataset:
    """Build the deterministic train + balanced-OOD pilot dataset.

    Only ``dataset.train`` may be used to fit tokenizers and model weights.
    ``dataset.ood`` has never been seen during fitting.  OOD evaluation sets
    contain exactly equal counts of the three answers at every length.
    """

    train_lengths = _validate_lengths(train_lengths)
    ood_lengths = _validate_lengths(ood_lengths)
    benchmarks = tuple(benchmarks)
    if not benchmarks:
        raise ValueError("benchmarks must not be empty")
    for benchmark in benchmarks:
        if benchmark not in BENCHMARKS:
            raise ValueError(f"unknown benchmark: {benchmark!r}")
    if int(train_per_length) < 1 or int(eval_per_answer) < 1:
        raise ValueError("train_per_length and eval_per_answer must be >= 1")
    train: list[KoreanTaskExample] = []
    ood: list[KoreanTaskExample] = []
    for benchmark in benchmarks:
        train.extend(
            generate_train_examples(
                benchmark,
                lengths=train_lengths,
                n_per_length=int(train_per_length),
                seed=_derive_seed(seed, "train", benchmark),
            )
        )
        ood.extend(
            generate_balanced_eval_examples(
                benchmark,
                lengths=ood_lengths,
                per_answer=int(eval_per_answer),
                seed=_derive_seed(seed, "ood", benchmark),
            )
        )
    return PilotDataset(
        train=tuple(train),
        ood=tuple(ood),
        seed=int(seed),
        train_per_length=int(train_per_length),
        eval_per_answer=int(eval_per_answer),
    )


# ---------------------------------------------------------------------------
# Parsing and verification of generated strings
# ---------------------------------------------------------------------------
class CompletionFormatError(ValueError):
    """Raised when text is not exactly the pilot completion envelope."""


_COMPLETION_PATTERN = re.compile(
    r"^<생각>(?P<thought>.*?)</생각><답>(?P<answer>.*?)</답>$", re.DOTALL
)


def parse_completion(text: str) -> tuple[tuple[str, ...], str]:
    """Parse ``<생각>s0→s1→...</생각><답>ans</답>`` strictly.

    Surrounding whitespace and whitespace around arrows is tolerated; any
    other leading/trailing text, a missing tag, an empty state, or an empty
    answer raises :class:`CompletionFormatError`.  State strings themselves
    are compared exactly (e.g. box states have no spaces around commas).
    """

    if not isinstance(text, str):
        raise CompletionFormatError("completion must be a string")
    match = _COMPLETION_PATTERN.fullmatch(text.strip())
    if match is None:
        raise CompletionFormatError(
            "completion must be exactly <생각>...</생각><답>...</답>"
        )
    states = tuple(part.strip() for part in match.group("thought").split(ARROW))
    answer = match.group("answer").strip()
    if not states or any(state == "" for state in states):
        raise CompletionFormatError("thought must be a non-empty arrow-joined state trace")
    if answer == "":
        raise CompletionFormatError("answer must be non-empty")
    return states, answer


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    format_ok: bool
    thought_ok: bool
    answer_ok: bool
    parsed_answer: str | None
    parsed_states: tuple[str, ...]
    error: str | None


def verify_completion(
    example: KoreanTaskExample, generated: str
) -> VerificationResult:
    """Grade a generated completion against gold states and gold answer.

    ``format_ok``: the string parses as the two-tag envelope.
    ``thought_ok``: parsed state trace equals ``example.state_trace`` exactly
    (start state + every intermediate state).
    ``answer_ok``: parsed answer equals ``example.answer``.
    """

    try:
        states, answer = parse_completion(generated)
    except CompletionFormatError as exc:
        return VerificationResult(
            ok=False,
            format_ok=False,
            thought_ok=False,
            answer_ok=False,
            parsed_answer=None,
            parsed_states=(),
            error=str(exc),
        )
    thought_ok = states == tuple(example.state_trace)
    answer_ok = answer == example.answer
    errors: list[str] = []
    if not thought_ok:
        errors.append("thought state trace does not match the gold trace")
    if not answer_ok:
        errors.append(f"parsed answer {answer!r} != gold answer {example.answer!r}")
    return VerificationResult(
        ok=thought_ok and answer_ok,
        format_ok=True,
        thought_ok=thought_ok,
        answer_ok=answer_ok,
        parsed_answer=answer,
        parsed_states=states,
        error="; ".join(errors) if errors else None,
    )


def chance_accuracy(benchmark: str | None = None) -> float:
    """Theoretical answer-only chance accuracy: 1/3 for either pilot task.

    The balanced evaluation generator fixes the gold-answer marginal to be
    uniform (three answers) at every length, so a blind/answer-only/count-only
    predictor has chance accuracy exactly 1/3.  The gold answer is invariant
    under a uniform random start state because every rule is a permutation.
    """

    if benchmark is not None and benchmark not in BENCHMARKS:
        raise ValueError(f"unknown benchmark: {benchmark!r}")
    return THEORETICAL_CHANCE_ACCURACY


def answer_distribution(examples: Iterable[KoreanTaskExample]) -> dict[str, int]:
    """Gold-answer counts, for checking empirical chance balance."""

    counts: dict[str, int] = {}
    for example in examples:
        counts[example.answer] = counts.get(example.answer, 0) + 1
    return dict(sorted(counts.items()))


# ---------------------------------------------------------------------------
# Supervised encoding, completion-only loss mask, collator
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SupervisedEncoding:
    """Causal-LM style supervised encoding of one example.

    ``input_ids = prompt_ids + completion_ids`` where ``completion_ids`` are
    the tokenized target completion, plus EOS when ``add_eos=True``.
    ``labels`` equals ``input_ids`` on completion positions and is -100 on
    prompt positions; ``loss_mask`` is True exactly on completion positions.
    A standard causal-LM loss shifts internally: logits at position t-1
    predict labels[t] (and are supervised iff loss_mask[t] is True).  The
    prompt's final token is therefore the context that predicts the first
    supervised completion token.  ``prompt_ids``/``completion_ids`` are kept
    separately for wrappers that use an encoder/decoder split.
    """

    example_id: str
    benchmark: str
    split: str
    length: int
    prompt_ids: tuple[int, ...]
    completion_ids: tuple[int, ...]
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    loss_mask: tuple[bool, ...]
    add_eos: bool = True

    def __post_init__(self) -> None:
        total = len(self.input_ids)
        if len(self.labels) != total or len(self.loss_mask) != total:
            raise ValueError("input_ids, labels and loss_mask must share a length")
        prompt_len = len(self.prompt_ids)
        if prompt_len + len(self.completion_ids) != total:
            raise ValueError("input_ids must equal prompt_ids + completion_ids")
        if tuple(self.input_ids[:prompt_len]) != self.prompt_ids:
            raise ValueError("prompt_ids do not match the input_ids prefix")
        if tuple(self.input_ids[prompt_len:]) != self.completion_ids:
            raise ValueError("completion_ids do not match the input_ids suffix")
        for index, (label, mask) in enumerate(zip(self.labels, self.loss_mask)):
            if bool(mask) != (label != IGNORE_INDEX):
                raise ValueError(f"loss_mask/labels disagree at position {index}")
            if index < prompt_len and mask:
                raise ValueError("prompt positions must not be supervised")
            if index >= prompt_len and label != self.input_ids[index]:
                raise ValueError("completion labels must equal completion token ids")

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_ids)

    @property
    def completion_len(self) -> int:
        return len(self.completion_ids)

    @property
    def total_len(self) -> int:
        return len(self.input_ids)


def encode_supervised(
    example: KoreanTaskExample,
    tokenizer: KoreanTokenizerBase,
    *,
    add_eos: bool = True,
) -> SupervisedEncoding:
    """Tokenize prompt and completion separately and build the loss mask.

    Only the completion (including its ``<생각>…</생각><답>…</답>`` tags and an
    optional EOS) is supervised.  Prompt tokens have label -100 and mask False.
    The pilot tokenizers do not merge across the prompt's trailing newline, so
    this equals tokenizing the full example text; that invariant is tested.
    """

    prompt_ids = tuple(int(i) for i in tokenizer.encode(example.prompt))
    completion_ids = tuple(
        int(i) for i in tokenizer.encode(example.completion)
    )
    if add_eos:
        completion_ids = completion_ids + (int(tokenizer.eos_token_id),)
    if not prompt_ids:
        raise ValueError("prompt encoded to zero tokens")
    if not completion_ids:
        raise ValueError("completion encoded to zero tokens")
    input_ids = prompt_ids + completion_ids
    labels = (IGNORE_INDEX,) * len(prompt_ids) + completion_ids
    loss_mask = (False,) * len(prompt_ids) + (True,) * len(completion_ids)
    return SupervisedEncoding(
        example_id=example.id,
        benchmark=example.benchmark,
        split=example.split,
        length=example.length,
        prompt_ids=prompt_ids,
        completion_ids=completion_ids,
        input_ids=input_ids,
        labels=labels,
        loss_mask=loss_mask,
        add_eos=add_eos,
    )


@dataclass
class SupervisedBatch:
    """Right-padded tensors returned by the collator."""

    input_ids: torch.Tensor
    labels: torch.Tensor
    loss_mask: torch.Tensor
    attention_mask: torch.Tensor
    lengths: torch.Tensor
    prompt_lengths: torch.Tensor
    example_ids: tuple[str, ...]

    def __len__(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def batch_size(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def max_len(self) -> int:
        return int(self.input_ids.shape[1])


def collate_supervised(
    encoded_examples: Sequence[SupervisedEncoding],
    *,
    pad_token_id: int = PAD_TOKEN_ID,
) -> SupervisedBatch:
    """Right-pad encoded examples to a batch.

    Padding uses ``pad_token_id`` in ``input_ids``, label -100, loss_mask
    False and attention_mask 0.  All returned tensors are CPU ``torch``
    tensors; move the batch yourself if your training code uses another
    device.  ``loss_mask`` is bool; ids/labels/attention_mask are long.
    """

    encoded = list(encoded_examples)
    if not encoded:
        raise ValueError("cannot collate an empty list of examples")
    if not all(isinstance(item, SupervisedEncoding) for item in encoded):
        raise TypeError("collate_supervised expects SupervisedEncoding items")
    batch_size = len(encoded)
    max_len = max(item.total_len for item in encoded)
    pad_id = int(pad_token_id)
    input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    labels = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=torch.long)
    loss_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    lengths = torch.empty(batch_size, dtype=torch.long)
    prompt_lengths = torch.empty(batch_size, dtype=torch.long)
    for row, item in enumerate(encoded):
        length = item.total_len
        input_ids[row, :length] = torch.tensor(item.input_ids, dtype=torch.long)
        labels[row, :length] = torch.tensor(item.labels, dtype=torch.long)
        loss_mask[row, :length] = torch.tensor(item.loss_mask, dtype=torch.bool)
        attention_mask[row, :length] = 1
        lengths[row] = length
        prompt_lengths[row] = item.prompt_len
    return SupervisedBatch(
        input_ids=input_ids,
        labels=labels,
        loss_mask=loss_mask,
        attention_mask=attention_mask,
        lengths=lengths,
        prompt_lengths=prompt_lengths,
        example_ids=tuple(item.example_id for item in encoded),
    )


class KoreanSupervisedCollator:
    """``torch.utils.data.DataLoader``-compatible collator.

    Example::

        collator = KoreanSupervisedCollator(tokenizer, add_eos=True)
        batch = collator(dataset.train[:8])
        # batch.input_ids: [8, T], batch.labels: [8, T],
        # batch.loss_mask: [8, T] bool, batch.attention_mask: [8, T]
    """

    def __init__(
        self,
        tokenizer: KoreanTokenizerBase,
        *,
        add_eos: bool = True,
        pad_token_id: int | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.add_eos = bool(add_eos)
        if pad_token_id is None:
            pad_token_id = tokenizer.pad_token_id
        self.pad_token_id = int(pad_token_id)

    def encode(self, example: KoreanTaskExample) -> SupervisedEncoding:
        return encode_supervised(
            example, self.tokenizer, add_eos=self.add_eos
        )

    def __call__(
        self, examples: Sequence[KoreanTaskExample | SupervisedEncoding]
    ) -> SupervisedBatch:
        encoded: list[SupervisedEncoding] = []
        for item in examples:
            if isinstance(item, SupervisedEncoding):
                encoded.append(item)
            else:
                encoded.append(self.encode(item))
        return collate_supervised(encoded, pad_token_id=self.pad_token_id)


def batch_encode_supervised(
    examples: Sequence[KoreanTaskExample],
    tokenizer: KoreanTokenizerBase,
    *,
    add_eos: bool = True,
    pad_token_id: int | None = None,
) -> SupervisedBatch:
    """One-call convenience wrapper around :class:`KoreanSupervisedCollator`."""

    return KoreanSupervisedCollator(
        tokenizer, add_eos=add_eos, pad_token_id=pad_token_id
    )(examples)


__all__ = [
    "THOUGHT_OPEN",
    "THOUGHT_CLOSE",
    "ANSWER_OPEN",
    "ANSWER_CLOSE",
    "ARROW",
    "TRAIN_LENGTHS",
    "OOD_LENGTHS",
    "DEFAULT_SEED",
    "BENCHMARKS",
    "THEORETICAL_CHANCE_ACCURACY",
    "IGNORE_INDEX",
    "COLORS",
    "COLOR_RULES",
    "COLOR_OPERATIONS",
    "OBJECTS",
    "POSITIONS",
    "BOX_OPERATIONS",
    "OOV_STRESS_TEXTS",
    "apply_color_rule",
    "apply_box_rule",
    "KoreanTaskExample",
    "generate_train_examples",
    "generate_balanced_eval_examples",
    "PilotDataset",
    "build_pilot_dataset",
    "CompletionFormatError",
    "parse_completion",
    "VerificationResult",
    "verify_completion",
    "chance_accuracy",
    "answer_distribution",
    "SupervisedEncoding",
    "SupervisedBatch",
    "encode_supervised",
    "collate_supervised",
    "KoreanSupervisedCollator",
    "batch_encode_supervised",
]
