"""E72: flexible Korean surface forms for the four 7-state rule dialogues.

This is an additive paraphrase front end.  Fixed-template parsers are tried
first by UnifiedDialogueManager; only inputs they reject reach this parser.
State names that are single Hangul syllables use boundary/particle guards so
ordinary words such as 일차, 이동 or 반사 are not mistaken for states.
"""
from __future__ import annotations

import re

from .affine_dialogue import AFFINE_NAMES, make_affine_prompt
from .dihedral_dialogue import D7_NAMES, make_d7_prompt
from .program_dialogue import make_program_prompt
from .tool_sequence_dialogue import make_sequence_prompt


PARAPHRASE_FAMILIES = ("affine", "d7", "program", "toolseq")
_NAMES = {
    "affine": AFFINE_NAMES,
    "program": AFFINE_NAMES,
    "toolseq": AFFINE_NAMES,
    "d7": D7_NAMES,
}
_PARTICLE = r"(?:은|는|이|가|을|를|으로|로|의|와|과|도|만|에는|에서|부터|까지|보다)?"
_FAMILY_TERMS = {
    "affine": ("일차 규칙", "일차함수 규칙", "일차 함수 규칙", "일차함수", "1차 규칙", "1차함수 규칙"),
    "d7": ("이동·반사 규칙", "이동 반사 규칙", "이동·반사", "이동 반사", "이동과 반사", "이동 및 반사"),
    "program": ("원자 규칙", "원자프로그램", "원자 프로그램", "원자연산 규칙", "원자 연산 규칙"),
    "toolseq": ("도구 조합 규칙", "도구조합 규칙", "도구 조합"),
}


def _alt(names):
    return "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))


def _token(names):
    return (
        rf"(?<![가-힣])(?:{_alt(names)})(?={_PARTICLE}(?![가-힣]))"
    )


_NAME_RES = {fam: re.compile(_token(names)) for fam, names in _NAMES.items()}
_ARROW_RES = {
    fam: re.compile(rf"({_token(names)})\s*(?:→|->|=>|⇒)\s*({_token(names)})")
    for fam, names in _NAMES.items()
}
_SENTENCE_RES = {
    fam: re.compile(
        rf"({_token(names)})\s*(?:은|는|이|가)\s*({_token(names)})"
        r"\s*(?:(?:이|가|으로|로)\s*)?"
        r"(?:돼요|돼|됩니다|된다|되었어요|가요|간다|가|해요|해)"
    )
    for fam, names in _NAMES.items()
}
_NEXT_RES = {
    fam: re.compile(
        rf"({_token(names)})\s*다음(?:에는|은|엔)?\s+({_token(names)})"
    )
    for fam, names in _NAMES.items()
}
_QUERY_NEXT_RES = {
    fam: re.compile(rf"{_token(names)}\s*(?:은|는|이|가)?\s*다음")
    for fam, names in _NAMES.items()
}


def detect_rule_families(text: str) -> tuple[str, ...]:
    """Return all families whose specific marker phrases occur in text."""
    return tuple(
        fam for fam, terms in _FAMILY_TERMS.items()
        if any(term in text for term in terms)
    )


def detect_rule_family(text: str):
    fams = detect_rule_families(text)
    return fams[0] if len(fams) == 1 else None


def _collect_matches(text: str, family: str):
    raw = []
    for pattern in (_ARROW_RES[family], _SENTENCE_RES[family], _NEXT_RES[family]):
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


def parse_paraphrase_prompt(text: str, family: str | None = None):
    """Return (before_ids, after_ids, query_id) for one of the 7-state families."""
    if family is None:
        family = detect_rule_family(text)
    if family not in PARAPHRASE_FAMILIES:
        raise ValueError("not a supported 7-state paraphrase family")
    if "숨은 규칙" in text:
        raise ValueError("E19 hidden-rule prompt is not a paraphrase target")
    names = _NAMES[family]
    name_to_id = {name: i for i, name in enumerate(names)}
    matches = _collect_matches(text, family)
    if not matches:
        raise ValueError("no state→state example pairs found")
    pieces = []
    cursor = 0
    for start, end, _left, _right in matches:
        pieces.append(text[cursor:start])
        pieces.append(" " * (end - start))
        cursor = end
    pieces.append(text[cursor:])
    remaining = "".join(pieces)
    qnext = list(_QUERY_NEXT_RES[family].finditer(remaining))
    if qnext:
        # Prefer the state immediately followed by "다음" (the actual query).
        # This avoids stray state-syllable words in trailing notes such as
        # "이 규칙은 ... 일 수도 있습니다".
        q_name = _NAME_RES[family].search(qnext[-1].group(0))
        if q_name is None:
            raise ValueError("query state not found in question phrase")
        query_name = q_name.group(0)
    else:
        query_mentions = list(_NAME_RES[family].finditer(remaining))
        if not query_mentions:
            raise ValueError("no query state found outside demo pairs")
        # backward-compatible E38-like fallback: last remaining state mention
        query_name = query_mentions[-1].group(0)
    explicit = re.search(r"상태\s*수\s*[:：]?\s*(\d+)", text)
    if explicit and int(explicit.group(1)) != len(names):
        raise ValueError("declared state count is not 7 for this family")
    before = tuple(name_to_id[left] for _s, _e, left, _r in matches)
    after = tuple(name_to_id[right] for _s, _e, _l, right in matches)
    query = name_to_id[query_name]
    return before, after, query


def canonicalize_paraphrase(text: str):
    """Return (family, canonical_prompt) or None if not recognized."""
    family = detect_rule_family(text)
    if family is None:
        return None
    try:
        before, after, query = parse_paraphrase_prompt(text, family)
    except (ValueError, KeyError):
        return None
    canonical = canonical_prompt_for(family, before, after, query)
    return family, canonical


def canonical_prompt_for(family: str, before, after, query: int) -> str:
    if family == "affine":
        return make_affine_prompt(before, after, query)
    elif family == "d7":
        return make_d7_prompt(before, after, query)
    elif family == "program":
        return make_program_prompt(before, after, query)
    else:
        return make_sequence_prompt(before, after, query)


def _family_phrase(family: str) -> str:
    return {
        "affine": "일차함수 규칙",
        "d7": "이동·반사 규칙",
        "program": "원자 규칙",
        "toolseq": "도구 조합 규칙",
    }[family]


def paraphrase_variants(family: str, before, after, query: int) -> list[str]:
    """Five Korean surface variants for round-trip evaluation."""
    names = _NAMES[family]
    b = [names[int(x)] for x in before]
    a = [names[int(x)] for x in after]
    q = names[int(query)]
    phrase = _family_phrase(family)
    pairs = list(zip(b, a))
    comma = ", ".join(f"{x}→{y}" for x, y in pairs)
    arrow = " / ".join(f"{x} -> {y}" for x, y in pairs)
    numbered = "\n".join(f"{i + 1}. {x} ⇒ {y}" for i, (x, y) in enumerate(pairs))
    sentences = " ".join(f"{x}은 {y}가 돼요." for x, y in pairs)
    prose = "; ".join(f"{x} 다음에는 {y}" for x, y in pairs)
    return [
        f"{phrase}을 예시로 알려줄게.\n상태 수: 7\n예시: {comma}\n질문: {q} 다음은?\n",
        f"{phrase} 힌트: {arrow}\n질문: {q} 다음은 뭐예요?\n",
        f"{phrase} 예제:\n{numbered}\n질문: {q} 다음은?\n",
        f"{phrase} 예시! {sentences} 질문: {q} 다음은?\n",
        f"{phrase} 단서: {prose}.\n그럼 {q} 다음은 무엇일까요?\n",
    ]


__all__ = [
    "PARAPHRASE_FAMILIES", "detect_rule_family", "detect_rule_families", "parse_paraphrase_prompt",
    "canonicalize_paraphrase", "canonical_prompt_for", "paraphrase_variants",
]
