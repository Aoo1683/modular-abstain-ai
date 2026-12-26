import random
from pathlib import Path

import torch

from hangul_core.data import load_color_benchmark
from hangul_core.dialogue import LimitedDialogueManager
from hangul_core.dialogue_intents import (
    HELD_OUT_UTTERANCES,
    PROBE_UTTERANCES,
    TRAIN_UTTERANCES,
    DialogueIntentClassifier,
    keyword_intent,
)


ROOT = Path(__file__).resolve().parents[1]


def test_intent_sets_are_nonempty_and_disjoint():
    train = {t for texts in TRAIN_UTTERANCES.values() for t in texts}
    held = {t for texts in HELD_OUT_UTTERANCES.values() for t in texts}
    probe = {t for texts in PROBE_UTTERANCES.values() for t in texts}
    assert train and held and probe
    assert train.isdisjoint(held) and train.isdisjoint(probe) and held.isdisjoint(probe)
    assert keyword_intent("왜?") == "explain"
    assert keyword_intent("오늘 날씨 어때?") is None


def test_intent_classifier_forward_and_untrained_prediction():
    vocab = {"<pad>": 0, "<unk>": 1, "왜": 2, "?": 3, "답": 4}
    clf = DialogueIntentClassifier(vocab, ("explain", "repeat_answer"))
    label, confidence = clf.predict("왜?")
    assert label in ("explain", "repeat_answer")
    assert 0.0 <= confidence <= 1.0
    logits = clf.model(torch.tensor([[2, 3]]), torch.tensor([[True, True]]))
    assert logits.shape == (1, 2)


def test_trained_intent_classifier_and_manager_integration():
    path = ROOT / "results/hangul_core/e14_intent_classifier_aug_seed0/classifier.pt"
    clf = DialogueIntentClassifier.load(path)
    assert clf.predict("그렇게 된 까닭이 있어?")[0] == "explain"
    assert clf.predict("이 대화 다 잊어줘")[0] == "reset"
    manager = LimitedDialogueManager.from_default_checkpoints(
        rng=random.Random(0), intent_classifier=clf
    )
    example = load_color_benchmark(
        style="compact", train_per_length=48, eval_per_answer=16
    ).id_eval[0]
    assert manager.handle(example.prompt).intent == "solve"
    t = manager.handle("그렇게 된 까닭이 있어?")
    assert t.intent == "explain"
    t = manager.handle("결론만 딱 말해 줘")
    assert t.intent == "repeat_answer"
    t = manager.handle("이 대화 다 잊어줘")
    assert t.intent == "reset"
