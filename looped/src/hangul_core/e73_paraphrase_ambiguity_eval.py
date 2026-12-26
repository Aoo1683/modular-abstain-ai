"""E73: false-positive controls and ambiguous-family clarification for paraphrases."""
from __future__ import annotations

import json
from collections import Counter
from itertools import permutations
from pathlib import Path

from .seven_state_paraphrase import (
    PARAPHRASE_FAMILIES,
    canonicalize_paraphrase,
    detect_rule_families,
    paraphrase_variants,
)
from .unified_dialogue import UnifiedDialogueManager


def _loose_old(text: str) -> bool:
    return ("원자" in text) or ("도구" in text and "조합" in text) or ("일차" in text) or ("이동" in text and "반사" in text)


def main() -> None:
    negatives = [
        "이 문제는 일차적으로 접근해 보자.",
        "빛은 물체를 만나 반사될 수 있다.",
        "사람의 이동 수단이 다양해졌다.",
        "도구를 조합하는 연습을 했다.",
        "원자 단위의 규칙은 물리학에서 다룬다.",
        "일차 함수에 대해 배웠다.",
        "1차 함수 그래프를 그려 보았다.",
        "그는 빠르게 이동했고 반사 신경도 좋았다.",
    ]
    new_fp = sum(bool(detect_rule_families(s)) for s in negatives)
    old_fp = sum(_loose_old(s) for s in negatives)
    phrases = {
        "affine": "일차함수 규칙", "d7": "이동·반사 규칙",
        "program": "원자 규칙", "toolseq": "도구 조합 규칙",
    }
    variants = {
        fam: paraphrase_variants(fam, (0, 1, 2), (1, 2, 3), 4)[0]
        for fam in PARAPHRASE_FAMILIES
    }
    ambiguous = []
    for a, b in permutations(PARAPHRASE_FAMILIES, 2):
        text = variants[a] + f"\n참고: 이 규칙은 {phrases[b]}일 수도 있습니다."
        ambiguous.append((a, b, text))
    u = UnifiedDialogueManager.from_default_checkpoints()
    clar = Counter()
    for a, b, text in ambiguous:
        fams = detect_rule_families(text)
        good_detect = a in fams and b in fams and canonicalize_paraphrase(text) is None
        t = u.handle(text)
        clar[t.intent] += 1
        if t.intent != "clarify_rule_family":
            raise AssertionError((a, b, t.intent, t.reply))
        if t.answer is not None or t.ok is not False:
            raise AssertionError("clarification must have answer=None, ok=False")
    # single-family prompts still route/solve correctly (E72 smoke after tighter detection).
    single_ok = 0
    single_variants = dict(variants)
    single_variants["affine"] = paraphrase_variants("affine", (0, 1), (1, 2), 2)[0]
    single_variants["d7"] = paraphrase_variants("d7", (0, 1), (1, 2), 2)[0]
    for fam, text in single_variants.items():
        u.handle("초기화")
        t = u.handle(text)
        if u.active == fam and t.intent not in ("parse_error", "unsupported", "clarify_rule_family"):
            single_ok += 1
    out = {
        "experiment": "hangul_core_e73_paraphrase_ambiguity",
        "negative_controls_n": len(negatives),
        "old_loose_false_positive": old_fp,
        "new_phrase_false_positive": new_fp,
        "ambiguous_prompts_n": len(ambiguous),
        "clarification_intents": dict(clar),
        "clarification_answers_none": len(ambiguous),
        "single_family_routing_ok": single_ok,
    }
    path = Path("results/hangul_core/e73_paraphrase_ambiguity/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("WROTE", path)


if __name__ == "__main__":
    main()
