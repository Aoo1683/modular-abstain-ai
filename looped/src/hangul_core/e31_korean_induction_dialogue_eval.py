"""E31: Korean n=5/n=6 permutation-induction dialogue evaluation."""
from __future__ import annotations

import json
from pathlib import Path

from .korean_induction_dialogue import KoreanInductionDialogue
from .korean_permutation_induction import (
    STATE_NAMES,
    make_korean_prompt,
    prompt_from_tokens,
)
from .permutation_induction import (
    build_permutation_episodes,
    build_sampled_permutation_episodes,
    permutation_split,
)


def main() -> None:
    out = {"experiment": "hangul_core_e31_korean_induction_dialogue", "checks": []}

    def check(name, ok, detail=""):
        out["checks"].append({"name": name, "passed": bool(ok), "detail": detail})

    # n=5 Korean surface recheck over the full E24 test set.
    _tr5, te5 = permutation_split(n_states=5, train_count=96)
    e5 = build_permutation_episodes(te5, n_states=5)
    p5 = [prompt_from_tokens(e.tokens, n_states=5) for e in e5]
    dialog = KoreanInductionDialogue.from_checkpoints()
    n5_ok = 0
    for e, p in zip(e5, p5):
        ans = dialog.systems[5].answer(p)
        n5_ok += int(ans.answer == STATE_NAMES[e.target] and ans.ok)
    out["n5_korean_surface"] = {"n": len(e5), "accuracy": n5_ok / len(e5)}

    # n=6 Korean surface evaluation on E25's sampled held-out test episodes.
    _tr6, te6 = permutation_split(n_states=6, train_count=600)
    e6 = build_sampled_permutation_episodes(te6, n_states=6, orders_per_pair=1, seed=202)
    p6 = [prompt_from_tokens(e.tokens, n_states=6) for e in e6]
    state6 = ("빨강", "파랑", "노랑", "초록", "보라", "하양")
    n6_ok = 0
    for e, p in zip(e6, p6):
        ans = dialog.systems[6].answer(p)
        n6_ok += int(ans.answer == state6[e.target] and ans.ok)
    out["n6_korean_surface"] = {"n": len(e6), "accuracy": n6_ok / len(e6)}

    # Dialogue flow n=5.
    d = KoreanInductionDialogue.from_checkpoints()
    t = d.handle(p5[0])
    check("n5 prompt solved as thought/answer", t.intent == "permutation_solved" and t.answer == STATE_NAMES[e5[0].target] and "<생각>" in t.reply and "<답>" in t.reply)
    t = d.handle("왜?")
    check("why explains last thought", t.intent == "explain" and t.thought is not None and t.answer is not None and "생각:" in t.reply)
    t = d.handle("답만")
    check("answer only", t.intent == "repeat_answer" and t.answer == STATE_NAMES[e5[0].target])
    t = d.handle("다시 풀어줘")
    check("repeat solution", t.intent == "repeat_solution" and "<답>" in t.reply)
    t = d.handle("도와줘")
    check("help shows format", t.intent == "help" and "예시:" in t.reply and "질문:" in t.reply)

    # Dialogue flow n=6.
    t = d.handle(p6[0])
    check("n6 prompt solved in Korean dialogue", t.intent == "permutation_solved" and t.answer == state6[e6[0].target] and t.task == "korean_permutation_induction_n6", t.reply)
    out["sample_n6_prompt"] = p6[0]
    out["sample_n6_reply"] = t.reply
    t = d.handle("왜?")
    check("n6 explanation follows context", t.intent == "explain" and "다섯 쌍" in t.reply, t.reply)

    # Reset clears last answer; "왜?" then has no context.
    d.handle("초기화")
    t = d.handle("왜?")
    check("reset clears context", t.intent == "no_context")
    t = d.handle("그냥 안녕")
    check("unsupported stays honest", t.intent == "unsupported")

    # Locally inconsistent examples must abstain rather than answer.
    bad = make_korean_prompt((0, 0, 1, 2), (1, 3, 2, 4), 3)
    t = d.handle(bad)
    check("inconsistent examples abstain", t.intent == "permutation_inconsistent" and t.answer is None and t.ok is False, t.reply)

    # Dialogue n=6 parser roundtrip for all prompts.
    from .korean_permutation_induction import parse_korean_prompt
    roundtrip = all(
        parse_korean_prompt(p, n_states=6).tokens == e.tokens
        for p, e in zip(p6, e6)
    )
    out["n6_parser_roundtrip_rate"] = 1.0 if roundtrip else 0.0
    out["sample_n6_prompt"] = p6[0]
    out["sample_n5_prompt"] = p5[0]
    out["n_checks"] = len(out["checks"])
    out["n_passed"] = sum(c["passed"] for c in out["checks"])
    out["pass_rate"] = out["n_passed"] / out["n_checks"]

    path = Path("results/hangul_core/e31_korean_induction_dialogue/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps({k: out[k] for k in ("n5_korean_surface", "n6_korean_surface", "n6_parser_roundtrip_rate", "n_checks", "n_passed", "pass_rate")}, ensure_ascii=False))
    for c in out["checks"]:
        if not c["passed"]:
            print("FAILED", c)


if __name__ == "__main__":
    main()
