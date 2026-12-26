"""Build a small three-way capability probe for the minimal reasoning-core study.

Categories:
  * reasoning   : generated multi-step arithmetic multiple choice (4 options)
  * commonsense : 20 PIQA validation items (physical commonsense, 2 options)
  * language    : 20 BLiMP minimal pairs from 5 phenomena (2 options)

All option orders are shuffled with a fixed seed.  Each item stores the final
prompt text and the correct letter, so scoring is a single next-token decision.
"""
from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path

ROOT = Path("research/minimal_core/data")
ROOT.mkdir(parents=True, exist_ok=True)

BLIMP_BASE = "https://raw.githubusercontent.com/alexwarstadt/blimp/master/data/"
PHENOMENA = [
    "anaphor_number_agreement.jsonl",
    "determiner_noun_agreement_1.jsonl",
    "regular_plural_subject_verb_agreement_1.jsonl",
    "wh_island.jsonl",
    "principle_A_case_1.jsonl",
]
LETTERS = "ABCD"


def fetch(url: str) -> str:
    return urllib.request.urlopen(url, timeout=60).read().decode("utf-8")


def save_blimp() -> list[dict]:
    out = []
    for name in PHENOMENA:
        p = ROOT / name
        if not p.exists():
            p.write_text(fetch(BLIMP_BASE + name), encoding="utf-8")
        rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        # four pairs from each phenomenon, spread through the file
        picks = [rows[k] for k in (0, len(rows) // 4, len(rows) // 2, 3 * len(rows) // 4)]
        for j, r in enumerate(picks):
            out.append(
                {
                    "id": f"blimp-{name[:-6]}-{j}",
                    "phenomenon": name[:-6],
                    "good": r["sentence_good"],
                    "bad": r["sentence_bad"],
                }
            )
    assert len(out) == 20
    return out


def make_language(items: list[dict], rng: random.Random) -> list[dict]:
    out = []
    for it in items:
        flip = rng.random() < 0.5
        opts = [it["bad"], it["good"]] if flip else [it["good"], it["bad"]]
        ans = "B" if flip else "A"
        prompt = (
            "Which option is a grammatically correct English sentence?\n"
            f"A. {opts[0]}\n"
            f"B. {opts[1]}\n"
            "Reply with a single letter, A or B."
        )
        out.append(
            {
                "id": it["id"],
                "category": "language",
                "phenomenon": it["phenomenon"],
                "prompt": prompt,
                "options": opts,
                "answer": ans,
                "answer_index": ord(ans) - 65,
                "good": it["good"],
                "bad": it["bad"],
            }
        )
    return out


def make_piqa(rng: random.Random) -> list[dict]:
    raw = Path("research/qwen4_core/data/piqa_valid.jsonl")
    lab = Path("research/qwen4_core/data/piqa_valid_labels.lst")
    if not raw.exists() or not lab.exists():
        base = "https://raw.githubusercontent.com/ybisk/ybisk.github.io/master/piqa/data/"
        raw.write_text(fetch(base + "valid.jsonl"), encoding="utf-8")
        lab.write_text(fetch(base + "valid-labels.lst"), encoding="utf-8")
    rows = [json.loads(x) for x in raw.read_text(encoding="utf-8").splitlines() if x.strip()]
    labels = [int(x) for x in lab.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(rows) == len(labels)
    idxs = rng.sample(range(len(rows)), 20)
    out = []
    for n, i in enumerate(idxs):
        r = rows[i]
        gold_is_1 = labels[i] == 0  # PIQA labels: 0 -> sol1, 1 -> sol2
        good, bad = (r["sol1"], r["sol2"]) if gold_is_1 else (r["sol2"], r["sol1"])
        flip = rng.random() < 0.5
        opts = [bad, good] if flip else [good, bad]
        ans = "B" if flip else "A"
        prompt = (
            "Which solution is more physically plausible for the goal?\n"
            f"Goal: {r['goal']}\n"
            f"A. {opts[0]}\n"
            f"B. {opts[1]}\n"
            "Reply with a single letter, A or B."
        )
        out.append(
            {
                "id": f"piqa-{i}",
                "category": "commonsense",
                "prompt": prompt,
                "options": opts,
                "answer": ans,
                "answer_index": 1 if flip else 0,
                "source_index": i,
            }
        )
    return out


def make_reasoning(rng: random.Random) -> list[dict]:
    """Two generated items for each of ten arithmetic/word-problem templates."""

    def distractors(ans: int, cands: list[int]) -> list[int]:
        out = []
        for v in cands:
            v = int(v)
            if v >= 0 and v != ans and v not in out:
                out.append(v)
        k = 1
        while len(out) < 3:
            v = ans + k
            if v >= 0 and v != ans and v not in out:
                out.append(v)
            k += 1
        return out[:3]

    def add(q: str, a: int, b: int, c: int, kind: str):
        if kind == "add":
            ans = a + b
            ds = distractors(ans, [a + b + 1, a + b - 1, a + b + 10])
            text = f"What is {a} + {b}?"
        elif kind == "mul":
            ans = a * b
            ds = distractors(ans, [a * b + a, a * b - b, a * b + 10])
            text = f"What is {a} × {b}?"
        elif kind == "precedence":
            ans = a + b * c
            ds = distractors(ans, [(a + b) * c, a * b + c, ans + 1])
            text = f"What is {a} + {b} × {c}?"
        elif kind == "parens":
            ans = (a + b) * c
            ds = distractors(ans, [a + b * c, (a + b) * c + 10, (a + b) * c - 10])
            text = f"What is ({a} + {b}) × {c}?"
        elif kind == "apples":
            ans = a + b - c
            ds = distractors(ans, [a + b, a + b - c + 1, a + b - c - 5])
            text = f"Mia has {a} apples. She buys {b} more, then gives {c} away. How many apples does she have now?"
        elif kind == "boxes":
            ans = a * b
            ds = distractors(ans, [a + b, a * b + a, a * b - b])
            text = f"A box holds {a} pencils. {b} boxes are full. How many pencils are there?"
        elif kind == "train":
            ans = a * b
            ds = distractors(ans, [a + b, a * b + a, a * b - b])
            text = f"A train travels at {a} km/h for {b} hours. How far does it travel?"
        elif kind == "unknown":
            ans = b - a
            ds = distractors(ans, [b + a, b - a + 1, b - a - 2])
            text = f"A number plus {a} is {b}. What is the number?"
        elif kind == "money":
            ans = a + b - c
            ds = distractors(ans, [a + b, a + b - c + 1, a + b - c - 5])
            text = f"You have {a} dollars, earn {b}, and spend {c}. How many dollars remain?"
        elif kind == "subtract-add":
            ans = a - b + c
            ds = distractors(ans, [a - b - c, a + b - c, a - b + c + 1])
            text = f"What is {a} - {b} + {c}?"
        else:
            raise ValueError(kind)
        options = [ans] + ds
        rng.shuffle(options)
        correct = options.index(ans)
        letter = LETTERS[correct]
        q = (
            "Solve the problem and choose the correct option.\n"
            f"{text}\n"
            + "\n".join(f"{LETTERS[i]}. {v}" for i, v in enumerate(options))
            + "\nReply with a single letter, A, B, C, or D."
        )
        return {
            "id": "reason-auto-{}-{}".format(kind, c),
            "category": "reasoning",
            "prompt": q,
            "options": [str(x) for x in options],
            "answer": letter,
            "answer_index": correct,
            "correct_value": ans,
            "template": kind,
        }

    out = []
    kinds = [
        "add", "add", "mul", "mul", "precedence", "precedence",
        "parens", "parens", "apples", "apples", "boxes", "boxes",
        "train", "train", "unknown", "unknown", "money", "money",
        "subtract-add", "subtract-add",
    ]
    for n, kind in enumerate(kinds):
        a = rng.randint(11, 29)
        b = rng.randint(6, 19)
        c = rng.randint(2, 6)
        if kind in ("add", "mul", "unknown"):
            a, b = rng.randint(17, 79), rng.randint(8, 39)
            c = rng.randint(1, 9)
        if kind in ("apples", "money", "subtract-add"):
            a, b, c = rng.randint(40, 99), rng.randint(10, 30), rng.randint(5, 20)
        if kind == "boxes":
            a, b, c = rng.randint(8, 19), rng.randint(4, 12), rng.randint(1, 5)
        if kind == "train":
            a, b, c = rng.randint(30, 89), rng.randint(2, 8), rng.randint(1, 5)
        out.append(add("", a, b, c, kind))
    # ids are unique after assigning enumeration
    for i, it in enumerate(out):
        it["id"] = f"reason-auto-{i:02d}-{it['template']}"
    return out


def main() -> None:
    rng = random.Random(20261226)
    language = make_language(save_blimp(), rng)
    commonsense = make_piqa(rng)
    reasoning = make_reasoning(rng)
    all_items = reasoning + commonsense + language
    out = {
        "description": "Minimal-core capability triad: reasoning / commonsense / language",
        "seed": 20261226,
        "items": all_items,
        "counts": {c: sum(1 for x in all_items if x["category"] == c) for c in ["reasoning", "commonsense", "language"]},
    }
    (ROOT / "probe_triad.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", ROOT / "probe_triad.json", out["counts"])
    for c in ["reasoning", "commonsense", "language"]:
        print("\n--", c, "--")
        for x in [x for x in all_items if x["category"] == c][:2]:
            print(x["id"], x["answer"], x["prompt"][:350].replace("\n", " | "))


if __name__ == "__main__":
    main()
