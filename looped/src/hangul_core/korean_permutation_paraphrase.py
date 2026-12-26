"""Flexible Korean surface parser for permutation-induction prompts.

Supports arrow forms (→, ->, =>, ⇒), short Korean sentence pairs such as
"빨강은 파랑이 돼요", and query phrasings that leave the queried state as the
last remaining state mention.  It normalizes to the existing fixed-template
token representation; it does not change the learned core.
"""
from __future__ import annotations

import re

from .korean_permutation_induction import (
    KoreanInductionPrompt,
    encode_episode,
    state_names_for,
)


_ALL_NAMES = state_names_for(6)
_NAME_TO_ID = {name: i for i, name in enumerate(_ALL_NAMES)}
_ALT = "|".join(re.escape(name) for name in _ALL_NAMES)
_ARROW = re.compile(rf"({_ALT})\s*(?:→|->|=>|⇒)\s*({_ALT})")
_SENTENCE = re.compile(
    rf"({_ALT})\s*(?:은|는|이|가)\s*({_ALT})\s*(?:이|가|으로|로)?\s*"
    r"(?:돼요|돼|됩니다|된다|되었어요|가요|간다|가)"
)
_NAME = re.compile(_ALT)
_STATE_COUNT = re.compile(r"상태\s*수\s*[:：]?\s*(\d+)")


def _collect_matches(text: str):
    raw = []
    for pattern in (_ARROW, _SENTENCE):
        for m in pattern.finditer(text):
            raw.append((m.start(), m.end(), m.group(1), m.group(2)))
    raw.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    chosen = []
    last_end = -1
    for start, end, left, right in raw:
        if start < last_end:
            continue
        chosen.append((start, end, left, right))
        last_end = end
    return chosen


def parse_flexible_korean_prompt(text: str) -> tuple[int, KoreanInductionPrompt]:
    if "숨은 규칙" in text:
        raise ValueError("this is the old E19 hidden-rule induction prompt, not a permutation prompt")
    matches = _collect_matches(text)
    if not matches:
        raise ValueError("no state→state example pairs found")
    # Remove matched demo spans, then the last remaining state mention is the query.
    pieces = []
    cursor = 0
    for start, end, _left, _right in matches:
        pieces.append(text[cursor:start])
        pieces.append(" " * (end - start))
        cursor = end
    pieces.append(text[cursor:])
    remaining = "".join(pieces)
    query_mentions = list(_NAME.finditer(remaining))
    if not query_mentions:
        raise ValueError("no query state found outside the demo pairs")
    query_name = query_mentions[-1].group(0)
    explicit = _STATE_COUNT.search(text)
    all_ids = [_NAME_TO_ID[m.group(0)] for m in _NAME.finditer(text)]
    if explicit:
        n_states = int(explicit.group(1))
    else:
        n_states = max(len(matches) + 1, max(all_ids) + 1)
    if n_states not in (5, 6):
        raise ValueError(f"unsupported state count {n_states}")
    before = tuple(_NAME_TO_ID[left] for _start, _end, left, _right in matches)
    after = tuple(_NAME_TO_ID[right] for _start, _end, _left, right in matches)
    query = _NAME_TO_ID[query_name]
    if any(s >= n_states for s in before + after + (query,)):
        raise ValueError("state name outside declared state count")
    return n_states, KoreanInductionPrompt(
        prompt=text, demo_before=before, demo_after=after,
        query_state=query, tokens=encode_episode(before, after, query, n_states),
    )


def looks_like_korean_permutation_prompt(text: str) -> bool:
    if "숨은 규칙" in text:
        return False
    if not any(key in text for key in ("예시", "질문", "상태 수", "보기")):
        return False
    try:
        parse_flexible_korean_prompt(text)
    except ValueError:
        return False
    return True


__all__ = [
    "parse_flexible_korean_prompt", "looks_like_korean_permutation_prompt",
]
