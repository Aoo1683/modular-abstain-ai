"""E78 follow-up: confidence-threshold tradeoff for learned surface fallback."""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch

import hangul_core.e78_learned_surface_eval as ev
from .learned_seven_state_parser import (
    CharBiGRUTagger, FAMILIES, LearnedSevenStateParser,
)


def _hybrid(rows, parser, threshold):
    cov = exact = wrong = 0
    for row in rows:
        got = ev._rule_predict(row)
        if got is not None:
            fam = got[0]
            tuple_ok = got[1:] == (row["before"], row["after"], row["query"])
        else:
            pr = parser.predict(row["text"], threshold=threshold)
            if pr is None:
                continue
            fam = pr.family
            tuple_ok = (pr.before, pr.after, pr.query) == (
                row["before"], row["after"], row["query"]
            )
        cov += 1
        wrong += int(fam != row["family"])
        exact += int(fam == row["family"] and tuple_ok)
    return {"n": len(rows), "coverage": cov / len(rows), "exact_accuracy": exact / len(rows),
            "misroute_rate": wrong / len(rows),
            "misroute_rate_covered": wrong / cov if cov else 0.0}


def main() -> None:
    ck = torch.load(
        Path("results/hangul_core/e78_learned_surface/summary.pt"),
        map_location="cpu", weights_only=False,
    )
    model = CharBiGRUTagger(len(ck["vocab"]), embed_dim=24, hidden=48)
    model.load_state_dict(ck["state_dict"])
    parser = LearnedSevenStateParser(ck["vocab"], model)
    rng = random.Random(7801)
    rows = ev.make_rows(ev.TEST_TEMPLATES, 12, rng, noise_p=0.25, filler_p=0.25)
    base = ev._rule_metrics(rows)
    table = {str(t): _hybrid(rows, parser, t) for t in (0.0, 0.5, 0.8, 0.9, 0.95, 0.98)}
    out = {"experiment": "hangul_core_e78_threshold_probe", "seed": 7801,
           "n": len(rows), "rule_baseline": base, "thresholds": table}
    path = Path("results/hangul_core/e78_learned_surface/threshold_summary.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
