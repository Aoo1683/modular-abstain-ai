"""Layer-block and layer-type ablations of the probe triad on Qwen3.5-4B."""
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
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()
    print("loaded", round(time.time() - t0, 1), "s", flush=True)
    layers = model.model.language_model.layers
    assert len(layers) == 32
    full_attn = [3, 7, 11, 15, 19, 23, 27, 31]
    linear_attn = [i for i in range(32) if i not in full_attn]
    blocks = [list(range(4 * b, 4 * b + 4)) for b in range(8)]
    conditions = [("baseline", [])]
    conditions.append(("no_full_attn", full_attn))
    conditions.append(("no_linear_attn", linear_attn))
    for b, block in enumerate(blocks):
        conditions.append((f"skip_block_{b}_layers_{block[0]}_{block[-1]}", block))
    # coarse "keep only" conditions (skip complements)
    conditions.append(("keep_first_16_layers", list(range(16, 32))))
    conditions.append(("keep_last_16_layers", list(range(0, 16))))
    conditions.append(("keep_odd_blocks", [i for i in range(32) if (i // 4) % 2 == 0]))
    conditions.append(("keep_even_blocks", [i for i in range(32) if (i // 4) % 2 == 1]))

    records = []
    for name, skip in conditions:
        handles = []
        for idx in skip:
            handles.append(
                layers[idx].register_forward_hook(lambda mod, a, out: a[0])
            )
        t = time.time()
        results = score_items(model, tokenizer, items, batch_size=8)
        for h in handles:
            h.remove()
        summary = summarize(results)
        record = {"condition": name, "skipped": skip, "summary": summary}
        records.append(record)
        print(
            name,
            json.dumps(
                {
                    k: (round(v["accuracy"], 3), round(v["p_correct"], 3))
                    for k, v in summary.items()
                }
            ),
            "time",
            round(time.time() - t, 1),
            flush=True,
        )
        # Save incrementally after every condition.
        out = {
            "model": model_path,
            "probe": "reasoning 20 / PIQA 20 / BLiMP 20; baseline 0.70/0.75/0.80",
            "conditions": records,
        }
        Path("results/minimal_core/layer_ablations.json").write_text(
            json.dumps(out, indent=2), encoding="utf-8"
        )
    print("WROTE results/minimal_core/layer_ablations.json", flush=True)


if __name__ == "__main__":
    main()
