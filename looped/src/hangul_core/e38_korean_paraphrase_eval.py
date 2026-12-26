"""E38: Korean paraphrase robustness for the permutation-induction parser/dialogue."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .korean_induction_dialogue import KoreanInductionDialogue
from .korean_permutation_induction import make_korean_prompt, state_names_for
from .korean_permutation_paraphrase import (
    parse_flexible_korean_prompt,
)
from .permutation_induction import (
    build_permutation_episodes,
    build_sampled_permutation_episodes,
    permutation_split,
)
from .unified_dialogue import UnifiedDialogueManager


def _has_batchim(text: str) -> bool:
    ch = text[-1]
    return (ord(ch) - 0xAC00) % 28 != 0


def _topic(name: str) -> str:
    return name + ("은" if _has_batchim(name) else "는")


def _subject(name: str) -> str:
    return name + ("이" if _has_batchim(name) else "가")


def _demo_pairs(e, n):
    t = e.tokens
    return [(int(t[2 * i]), int(t[2 * i + 1]) - n) for i in range(n - 1)], int(t[-1]) - 2 * n


def templates(e, n):
    names = state_names_for(n)
    pairs, q = _demo_pairs(e, n)
    qname = names[q]
    out = {
        "ascii_semicolon": (
            "예시들: " + "; ".join(f"{names[b]} -> {names[a]}" for b, a in pairs)
            + f"\n질문: 그럼 {qname} 다음엔 뭐가 돼?"
        ),
        "sentence_daeyo": (
            "예시 문장:\n"
            + "\n".join(f"{_topic(names[b])} {_subject(names[a])} 돼요." for b, a in pairs)
            + f"\n질문: 그러면 {_topic(qname)}?"
        ),
        "numbered_arrows": (
            "\n".join(
                f"예시{i + 1}: {names[b]}=>{names[a]}"
                for i, (b, a) in enumerate(pairs)
            )
            + f"\n질문: {qname} 다음은?"
        ),
        "slash_arrows": (
            "예시: " + " / ".join(f"{names[b]}→{names[a]}" for b, a in pairs)
            + f"\n그럼 {qname} 다음엔?"
        ),
        "prose_sentence": (
            "규칙 예시를 보여줄게요. "
            + ", ".join(
                f"{_topic(names[b])} {_subject(names[a])} 돼요"
                for b, a in pairs
            )
            + f"\n그렇다면 {qname} 다음엔 뭐가 될까요?"
        ),
    }
    return out, pairs, q


def main() -> None:
    rng = random.Random(38)
    out = {"experiment": "hangul_core_e38_korean_paraphrase", "by_n": {}}
    for n, data_fn in ((5, build_permutation_episodes), (6, None)):
        _tr, te = permutation_split(n_states=n, train_count=96 if n == 5 else 600)
        eps = (
            data_fn(te, n_states=n)
            if n == 5
            else build_sampled_permutation_episodes(te, n_states=n, orders_per_pair=1, seed=202)
        )
        sample = rng.sample(eps, 200)
        dialog = KoreanInductionDialogue.from_checkpoints()
        stats = {}
        for tmpl in ("ascii_semicolon", "sentence_daeyo", "numbered_arrows", "slash_arrows", "prose_sentence"):
            parse_ok = 0
            roundtrip = 0
            dialogue_ok = 0
            for e in sample:
                ts, pairs, q = templates(e, n)
                prompt = ts[tmpl]
                try:
                    nn, parsed = parse_flexible_korean_prompt(prompt)
                    parse_ok += 1
                    roundtrip += int(
                        nn == n and parsed.tokens == e.tokens
                        and parsed.query_state == e.query_state
                    )
                except ValueError:
                    continue
                t = dialog.handle(prompt)
                dialogue_ok += int(
                    t.intent == "permutation_solved" and t.answer == state_names_for(n)[e.target]
                )
            stats[tmpl] = {
                "n": len(sample), "parse_rate": parse_ok / len(sample),
                "roundtrip_tokens_rate": roundtrip / len(sample),
                "dialogue_accuracy": dialogue_ok / len(sample),
            }
            print(n, tmpl, stats[tmpl], flush=True)
        out["by_n"][str(n)] = stats
        # Unified router check on one prose prompt.
        if n == 5:
            prompt = templates(sample[0], n)[0]["prose_sentence"]
            u = UnifiedDialogueManager.from_default_checkpoints()
            t = u.handle(prompt)
            out["unified_prose_route"] = {
                "intent": t.intent, "active": u.active,
                "answer": t.answer, "expected": state_names_for(n)[sample[0].target],
            }
            print("unified", out["unified_prose_route"], flush=True)
        # Partial paraphrase (explicit state count, sentence-style demos).
        if n == 5:
            e = sample[1]
            names = state_names_for(n)
            pairs, q = _demo_pairs(e, n)
            # Only n-2 demos, excluding the query.
            demo = [(b, a) for b, a in pairs if b != q][: n - 2]
            if len(demo) == n - 2:
                body = "예시 문장:\n" + "\n".join(
                    f"{_topic(names[b])} {_subject(names[a])} 돼요." for b, a in demo
                ) + f"\n질문: 그러면 {_topic(names[q])}?"
                prompt_partial = f"상태 수: 5\n{body}"
                d = KoreanInductionDialogue.from_checkpoints()
                t = d.handle(prompt_partial)
                out["partial_paraphrase"] = {
                    "intent": t.intent, "pending": d.pending_partial is not None,
                }
                print("partial", out["partial_paraphrase"], flush=True)
    path = Path("results/hangul_core/e38_korean_paraphrase/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)


if __name__ == "__main__":
    main()
