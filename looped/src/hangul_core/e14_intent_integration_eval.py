"""Compare rule-only vs learned-intent dialogue routing on unseen paraphrases."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .data import load_color_benchmark
from .dialogue import LimitedDialogueManager
from .dialogue_intents import DialogueIntentClassifier


def _new_manager(classifier=None):
    return LimitedDialogueManager.from_default_checkpoints(
        rng=random.Random(77), intent_classifier=classifier
    )


def main() -> None:
    classifier = DialogueIntentClassifier.load(
        "results/hangul_core/e14_intent_classifier_aug_seed0/classifier.pt"
    )
    example = load_color_benchmark(
        style="compact", train_per_length=48, eval_per_answer=16
    ).id_eval[0]
    # (message, expected turn intent after solving the color example)
    cases = [
        ("그렇게 된 까닭이 있어?", "explain"),
        ("그 답이 나온 경로를 보여줘", "explain"),
        ("결론만 딱 말해 줘", "repeat_answer"),
        ("그 문제 하나 더 다시해 줄래?", "resolve"),
        ("이번엔 어떤 문제 줄 거야?", "quiz"),
        ("이 대화 다 잊어줘", "reset"),
        ("오답이라고 생각해", "correction_query"),
        ("쓰는 방법 간단히 알려 줘", "help"),
        ("과제는 총 몇 종류야?", "list_tasks"),
        ("어서 와", "greeting"),
        ("오늘 점심 메뉴 추천해 줘", "unsupported"),
    ]
    rows = []
    for message, expected in cases:
        out = {"message": message, "expected": expected}
        for name, clf in (("rules_only", None), ("rules_plus_learned", classifier)):
            manager = _new_manager(clf)
            manager.handle(example.prompt)
            turn = manager.handle(message)
            out[name] = {"intent": turn.intent, "passed": turn.intent == expected}
            if name == "rules_only":
                out["rule_pass"] = turn.intent == expected
            else:
                out["learned_pass"] = turn.intent == expected
        rows.append(out)
    rules_passed = sum(r["rule_pass"] for r in rows)
    learned_passed = sum(r["learned_pass"] for r in rows)
    summary = {
        "experiment": "hangul_core_e14_intent_integration_probe",
        "classifier": "results/hangul_core/e14_intent_classifier_aug_seed0/classifier.pt",
        "definition": "after solving one color example, route an unseen follow-up utterance; rules_only manager vs manager with rule OR learned-intent labels",
        "n": len(rows),
        "rules_only_passed": rules_passed,
        "with_learned_passed": learned_passed,
        "rows": rows,
    }
    path = Path("results/hangul_core/e14_intent_integration.json")
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {path}")
    print(json.dumps({"rules_only": rules_passed, "with_learned": learned_passed, "n": len(rows)}))
    for r in rows:
        print(r["message"], r["expected"], "| rule", r["rules_only"]["intent"], "| hybrid", r["rules_plus_learned"]["intent"])


if __name__ == "__main__":
    main()
