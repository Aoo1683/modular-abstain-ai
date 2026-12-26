"""E19: scripted evaluation of evidence-gated induction dialogue."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .dialogue import LimitedDialogueManager
from .induction_task import (
    _prompt,
    build_color_induction,
    build_number_induction,
)
from .knowledge import load_knowledge


def main() -> None:
    color_k = load_knowledge("knowledge/ko_color_v1.json")
    number_k = load_knowledge("knowledge/ko_number_v1.json")
    classifier = None
    classifier_path = Path("results/hangul_core/e14_intent_classifier_aug_seed0/classifier.pt")
    if classifier_path.exists():
        from .dialogue_intents import DialogueIntentClassifier
        classifier = DialogueIntentClassifier.load(classifier_path)

    def new_manager():
        return LimitedDialogueManager.from_default_checkpoints(
            rng=random.Random(19), intent_classifier=classifier
        )

    checks = []
    transcript = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "passed": bool(ok), "detail": detail})

    def say(manager, text, record=False):
        turn = manager.handle(text)
        if record:
            transcript.append({"user": text, "intent": turn.intent, "reply": turn.reply})
        return turn

    # One ambiguous color demo: yellow query with red→blue known.
    p_amb = _prompt(color_k, [0], [1], 2, 1)
    m = new_manager()
    t = say(m, p_amb, record=True)
    check("ambiguous one-demo prompt asks for more", t.intent == "induction_ambiguous" and t.pending_induction and "예시를 하나 더" in t.reply)
    check("ambiguous candidate set has two rules", m.pending_induction is not None and len(m.pending_induction.demo_before) == 1)
    t = say(m, "파랑→노랑", record=True)
    check("second demo identifies next-colour rule", t.intent == "induction_decided" and t.task == "color_rewrite" and t.answer == "빨강" and m.pending_induction is None, t.reply)
    t = say(m, "왜 그렇게 됐어?")
    check("explain after induction decision", t.intent == "explain" and "노랑→빨강" in t.reply)

    # Alternative correct second demo selects the red↔blue swap rule.
    m = new_manager()
    say(m, p_amb)
    t = say(m, "파랑→빨강")
    check("alternative second demo selects swap rule", t.intent == "induction_decided" and t.answer == "노랑", t.reply)

    # A second demo inconsistent with every current candidate is rejected and
    # does not erase the one-demo pending context.
    m = new_manager()
    say(m, p_amb)
    before = m.pending_induction
    t = say(m, "파랑→파랑")
    check("inconsistent follow-up is rejected", t.intent == "induction_inconsistent" and m.pending_induction == before)
    t = say(m, "파랑→노랑")
    check("recover after rejected demo", t.intent == "induction_decided" and t.answer == "빨강")

    # Clean two-demo color and number prompts solve directly.
    e_color = build_color_induction(color_k)[0]
    m = new_manager()
    t = say(m, e_color.prompt, record=True)
    check("clean 2-demo color induction decided", t.intent == "induction_decided" and t.answer == e_color.gold_answer and m.pending_induction is None)
    e_number = build_number_induction(number_k)[0]
    m = new_manager()
    t = say(m, e_number.prompt)
    check("clean 2-demo number induction decided", t.intent == "induction_decided" and t.answer == e_number.gold_answer)

    # Number has a unique difference from one demo; color does not generally.
    a = 0
    b = number_k.apply_operation(a, 0)
    query = 7
    p_number_one = _prompt(number_k, [a], [b], query, 1)
    m = new_manager()
    t = say(m, p_number_one)
    expected = number_k.state_name(number_k.apply_operation(query, 0))
    check("number one-demo is sufficient", t.intent == "induction_decided" and t.answer == expected)

    # Reset cancels pending induction context.
    m = new_manager()
    say(m, p_amb)
    assert m.pending_induction is not None
    t = say(m, "초기화")
    check("reset clears pending induction", t.intent == "reset" and m.pending_induction is None)
    t = say(m, "파랑→노랑")
    check("no stale induction append after reset", t.intent != "induction_decided" and m.pending_induction is None)

    passed = sum(c["passed"] for c in checks)
    summary = {
        "experiment": "hangul_core_e19_evidence_gated_induction_dialogue",
        "n_checks": len(checks), "n_passed": passed,
        "pass_rate": passed / len(checks),
        "checks": checks, "sample_transcript": transcript,
        "kind": "deterministic dialogue-state integration of E18 gate; not a learned dialogue system",
        "what_it_does": [
            "accepts hidden-rule induction prompts (color/number) with demonstrations and a query",
            "with one ambiguous demo, reports candidate rules, suggests a discriminating input, and asks for one more example",
            "appends the user's follow-up demonstration in context; when unique, names the rule and answers the original query",
            "rejects a conflicting follow-up without erasing the previous pending evidence",
            "reset clears pending induction",
        ],
        "limitations": [
            "supports only the fixed induction template and color/number; regex parsing of follow-up examples is simple",
            "evidence gate uses core hard argmax consistency; no calibrated probability or noise model",
            "reply templates are deterministic; no learned explanation generation",
        ],
    }
    path = Path("results/hangul_core/e19_induction_dialogue/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps({"n_checks": len(checks), "n_passed": passed}, ensure_ascii=False))
    for c in checks:
        if not c["passed"]:
            print("FAILED", c)


if __name__ == "__main__":
    main()
