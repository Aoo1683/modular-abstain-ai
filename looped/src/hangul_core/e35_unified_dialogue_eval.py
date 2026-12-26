"""E35: scripted checks for the unified Korean dialogue router."""
from __future__ import annotations

import json
from pathlib import Path

from .data import load_color_benchmark
from .induction_task import build_color_induction
from .knowledge import load_knowledge
from .korean_permutation_induction import prompt_from_tokens
from .permutation_induction import (
    build_permutation_episodes,
    build_sampled_permutation_episodes,
    permutation_split,
)
from .unified_dialogue import UnifiedDialogueManager


def main() -> None:
    checks = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "passed": bool(ok), "detail": detail})

    u = UnifiedDialogueManager.from_default_checkpoints()
    # 1. Main task solve/explain/repeat route.
    e = load_color_benchmark(style="compact", train_per_length=48, eval_per_answer=16).id_eval[0]
    t = u.handle(e.prompt)
    check("main task prompt routes to main", t.intent == "solve" and t.task == "color_rewrite" and u.active == "main")
    t = u.handle("왜 그렇게 됐어?")
    check("main explanation stays in main", t.intent == "explain" and u.active == "main")
    t = u.handle("답만 말해줘")
    check("main answer-only stays in main", t.intent == "repeat_answer" and e.answer in t.reply)

    # 2. n=5 complete Korean permutation prompt routes to Korean induction dialogue.
    _tr, te5 = permutation_split(n_states=5, train_count=96)
    e5 = build_permutation_episodes(te5, n_states=5)[0]
    t = u.handle(prompt_from_tokens(e5.tokens, n_states=5))
    check("n5 permutation prompt routes to korean", t.intent == "permutation_solved" and u.active == "korean" and t.task == "korean_permutation_induction_n5")
    t = u.handle("왜?")
    check("korean followup routes to korean", t.intent == "explain" and t.task == "korean_permutation_induction_n5" and t.thought is not None)

    # 3. n=6 complete prompt routes to Korean permutation dialogue.
    _tr6, te6 = permutation_split(n_states=6, train_count=600)
    e6 = build_sampled_permutation_episodes(te6, n_states=6, orders_per_pair=1, seed=202)[0]
    t = u.handle(prompt_from_tokens(e6.tokens, n_states=6))
    check("n6 permutation prompt routes to korean", t.intent == "permutation_solved" and u.active == "korean" and t.task == "korean_permutation_induction_n6")

    # 4. Partial evidence pending + arrow follow-up stays in Korean dialogue.
    perm = (2, 4, 0, 3, 1)
    names = ("빨강", "파랑", "노랑", "초록", "보라")
    partial = (
        "상태 수: 5\n규칙을 예시로 알려줄게.\n"
        "예시: 빨강→노랑, 파랑→보라, 노랑→빨강\n질문: 보라 다음은?\n"
    )
    t = u.handle(partial)
    check("partial prompt routes to korean", t.intent == "permutation_ambiguous" and u.active == "korean" and u.korean.pending_partial is not None)
    t = u.handle("초록→초록")
    check("partial followup stays in korean and resolves", t.intent == "permutation_solved" and t.answer == names[perm[4]] and u.korean.pending_partial is None)

    # 5. Old E19 hidden-rule induction must stay in main (not mistaken for permutation).
    ck = load_knowledge("knowledge/ko_color_v1.json")
    old_ind = build_color_induction(ck)[0].prompt
    t = u.handle(old_ind)
    check("old E19 intro prompt routes to main", t.intent.startswith("induction_") and u.active == "main", t.intent)

    # 6. Reset clears both dialogue memories.
    u.handle("초기화")
    check("reset clears both managers", u.active is None and u.korean.last is None and u.korean.pending_partial is None and u.main.last_answer is None)

    # 7. Main quiz flow still works through the router.
    t = u.handle("색 규칙 문제 내줘")
    check("main quiz still routes", t.intent == "quiz" and u.main.pending_quiz is not None)
    t = u.handle("모르겠어")
    check("main quiz reveal still works", t.intent == "reveal_quiz" and u.main.pending_quiz is None)

    # 8. Unified help includes both conversation surfaces.
    t = u.handle("도와줘")
    check("help combines both surfaces", t.intent == "help" and "한국어 순열 규칙 귀납" in t.reply and "초기화" in t.reply)

    out = {
        "experiment": "hangul_core_e35_unified_dialogue_router",
        "n_checks": len(checks), "n_passed": sum(c["passed"] for c in checks),
        "checks": checks,
    }
    path = Path("results/hangul_core/e35_unified_dialogue/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print({"n_checks": out["n_checks"], "n_passed": out["n_passed"]})
    for c in checks:
        if not c["passed"]:
            print("FAILED", c)


if __name__ == "__main__":
    main()
