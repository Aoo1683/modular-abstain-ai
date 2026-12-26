"""E14: train and evaluate a learned Korean dialogue-act classifier."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

import torch

from .dialogue_intents import (
    HELD_OUT_UTTERANCES,
    INTENT_LABELS,
    PROBE_UTTERANCES,
    TRAIN_UTTERANCES,
    DialogueIntentClassifier,
    keyword_intent,
)
from .learned_parser import build_char_vocab
from .train_learned_parser import train_classifier


def _pairs(source: dict[str, list[str]]) -> list[tuple[str, int]]:
    label_to_id = {label: i for i, label in enumerate(INTENT_LABELS)}
    return [
        (text, label_to_id[label])
        for label, texts in source.items()
        for text in texts
    ]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-dir", type=Path, default=Path("results/hangul_core/e14_intent_classifier_seed0"))
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_pairs = _pairs(TRAIN_UTTERANCES)
    test_pairs = _pairs(HELD_OUT_UTTERANCES)
    probe_pairs = _pairs(PROBE_UTTERANCES)
    vocab = build_char_vocab([text for text, _ in train_pairs])
    clf = DialogueIntentClassifier(vocab, INTENT_LABELS)
    training = train_classifier(
        clf.model, train_pairs, vocab,
        steps=args.steps, batch_size=args.batch_size, lr=args.lr,
        seed=args.seed, device="cpu",
    )
    clf.save(args.out_dir / "classifier.pt")

    predictions = []
    for text, label_id in test_pairs:
        pred_label, confidence = clf.predict(text)
        rule_label = keyword_intent(text)
        predictions.append({
            "text": text, "gold": INTENT_LABELS[label_id], "pred": pred_label,
            "confidence": confidence, "rule_pred": rule_label,
        })
    correct = sum(p["pred"] == p["gold"] for p in predictions)
    rule_correct = sum(p["rule_pred"] == p["gold"] for p in predictions)
    rule_coverage = sum(p["rule_pred"] is not None for p in predictions) / len(predictions)
    per_label = {}
    for label in INTENT_LABELS:
        subset = [p for p in predictions if p["gold"] == label]
        per_label[label] = {
            "n": len(subset),
            "recall": sum(p["pred"] == label for p in subset) / len(subset),
            "rule_recall": sum(p["rule_pred"] == label for p in subset) / len(subset),
        }
    confusion = {gold: {pred: 0 for pred in INTENT_LABELS} for gold in INTENT_LABELS}
    for p in predictions:
        confusion[p["gold"]][p["pred"]] += 1
    mistakes = [p for p in predictions if p["pred"] != p["gold"]]
    probe_predictions = [
        (text, INTENT_LABELS[label_id], clf.predict(text)[0])
        for text, label_id in probe_pairs
    ]
    probe_correct = sum(pred == gold for _, gold, pred in probe_predictions)
    summary = {
        "experiment": "hangul_core_e14_learned_dialogue_intent",
        "config": vars(args) | {"out_dir": str(args.out_dir)},
        "n_train": len(train_pairs),
        "n_held_out": len(test_pairs),
        "vocab_size": len(vocab),
        "training": training,
        "held_out_accuracy": correct / len(predictions),
        "keyword_baseline_accuracy": rule_correct / len(predictions),
        "keyword_baseline_coverage": rule_coverage,
        "probe_n": len(probe_pairs),
        "probe_accuracy": probe_correct / len(probe_pairs),
        "probe_mistakes": [
            {"text": text, "gold": gold, "pred": pred}
            for text, gold, pred in probe_predictions if pred != gold
        ],
        "per_label": per_label,
        "confusion": confusion,
        "mistakes": mistakes,
        "rule_coverage": rule_coverage,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {args.out_dir / 'summary.json'}")
    print(json.dumps({
        "held_out": summary["held_out_accuracy"],
        "keyword_baseline": summary["keyword_baseline_accuracy"],
        "coverage": rule_coverage,
        "probe": summary["probe_accuracy"],
        "mistakes": [(m["text"], m["gold"], m["pred"]) for m in mistakes],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
