"""Evaluate the minimal-core probe triad on Qwen3.5-4B with optional layer skip."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer


def score_items(model, tokenizer, items, batch_size=8):
    """Return per-item correct-option probability, argmax option and correct flag."""
    all_results = []
    letter_ids = {L: tokenizer.encode(L, add_special_tokens=False)[0] for L in "ABCD"}
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": x["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for x in batch
        ]
        enc = tokenizer(
            prompts, padding=True, return_tensors="pt", add_special_tokens=False
        )
        enc = {k: v.to("cuda") for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc, logits_to_keep=1, use_cache=False)
        logits = out.logits[:, -1, :].float()  # [B, vocab]
        for i, x in enumerate(batch):
            n_opts = len(x["options"])
            ids = torch.tensor([letter_ids[L] for L in "ABCD"[:n_opts]], device="cuda")
            sub = logits[i, ids]
            probs = torch.softmax(sub, dim=-1)
            pred_idx = int(probs.argmax().item())
            all_results.append(
                {
                    "id": x["id"],
                    "category": x["category"],
                    "answer": x["answer"],
                    "n_options": n_opts,
                    "p_correct": float(probs[ord(x["answer"]) - 65].item()),
                    "pred": "ABCD"[pred_idx],
                    "correct": pred_idx == ord(x["answer"]) - 65,
                    "option_logits": [float(v) for v in sub.tolist()],
                }
            )
    return all_results


def summarize(results):
    out = {}
    for cat in ["reasoning", "commonsense", "language"]:
        rows = [r for r in results if r["category"] == cat]
        acc = sum(r["correct"] for r in rows) / len(rows)
        out[cat] = {
            "n": len(rows),
            "accuracy": acc,
            "p_correct": sum(r["p_correct"] for r in rows) / len(rows),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=r"C:\looped\models\Qwen3.5-4B")
    p.add_argument("--data", default="research/minimal_core/data/probe_triad.json")
    p.add_argument("--out", default="results/minimal_core/baseline_triad.json")
    p.add_argument("--ablate-layer", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    data = json.loads(Path(args.data).read_text(encoding="utf-8"))
    items = data["items"]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("loading model...", flush=True)
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()
    print("loaded", round(time.time() - t0, 1), "s", flush=True)
    # Locate the 32 decoder layers regardless of wrapper prefix.
    layers = None
    for name, module in model.named_modules():
        if name.endswith(".layers") and len(module) == 32:
            layers = module
            print("layers at", name, flush=True)
            break
    if layers is None:
        raise RuntimeError("could not locate 32 decoder layers")
    hook = None
    if args.ablate_layer is not None:
        idx = args.ablate_layer
        hook = layers[idx].register_forward_hook(lambda mod, a, out: a[0])
        print("SKIPPING layer", idx, flush=True)
    t = time.time()
    results = score_items(model, tokenizer, items, args.batch_size)
    if hook is not None:
        hook.remove()
    summary = summarize(results)
    print("SUMMARY", json.dumps(summary), "time", round(time.time() - t, 1), flush=True)
    out = {
        "model": args.model,
        "ablate_layer": args.ablate_layer,
        "summary": summary,
        "results": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
