"""Test 24-layer and 20-layer minimal-core layer subsets (drop late blocks)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from eval_triad import score_items, summarize


def main():
    data = json.loads(
        Path("research/minimal_core/data/probe_triad.json").read_text(encoding="utf-8")
    )
    items = data["items"]
    model_path = r"C:\looped\models\Qwen3.5-4B"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "left"
    print("loading...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()
    layers = model.model.language_model.layers
    conditions = [
        ("baseline_check", []),
        ("skip_block_7_keep_28", list(range(28, 32))),
        ("drop_blocks_6_7_keep_24", list(range(24, 32))),
        ("drop_blocks_5_6_7_keep_20", list(range(20, 32))),
    ]
    records = []
    for name, skip in conditions:
        handles = [
            layers[i].register_forward_hook(lambda mod, a, out: a[0]) for i in skip
        ]
        t = time.time()
        results = score_items(model, tokenizer, items, batch_size=8)
        for h in handles:
            h.remove()
        summary = summarize(results)
        records.append({"condition": name, "skipped": skip, "summary": summary})
        print(
            name,
            json.dumps(
                {k: (round(v["accuracy"], 3), round(v["p_correct"], 3)) for k, v in summary.items()}
            ),
            "time", round(time.time() - t, 1),
            flush=True,
        )
        Path("results/minimal_core/minimal_subsets.json").write_text(
            json.dumps({"conditions": records}, indent=2), encoding="utf-8"
        )
    print("WROTE results/minimal_core/minimal_subsets.json", flush=True)


if __name__ == "__main__":
    main()
