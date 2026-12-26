"""Full Qwen4-35B PLE-off baseline for all 20 items in one category."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path("research/qwen4_core").resolve()))
from stream_forward import StreamedQwen4Core


def summ(rows):
    n = len(rows)
    return {
        "n": n,
        "accuracy": sum(r["correct"] for r in rows) / n,
        "p_correct": sum(r["p_correct"] for r in rows) / n,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--category", required=True, choices=["commonsense", "reasoning", "language"])
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(
        r"C:\looped\models\ecore4b_qwen4core_top24", trust_remote_code=True
    )
    tok.padding_side = "left"
    items = [
        x
        for x in json.load(
            open("research/minimal_core/data/probe_triad.json", encoding="utf-8")
        )["items"]
        if x["category"] == args.category
    ]
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": x["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for x in items
    ]
    enc = tok(texts, padding=True, return_tensors="pt", add_special_tokens=False)
    ids, mask = enc["input_ids"].cuda(), enc["attention_mask"].cuda()
    print("category", args.category, "batch", tuple(ids.shape), "mask sum", int(mask.sum()), flush=True)
    t0 = time.time()
    core = StreamedQwen4Core(r"D:\cale_weights\qwen4_35b", device="cuda")
    print("streamer ready", round(time.time() - t0, 1), "s", flush=True)
    t = time.time()
    h = core.forward(ids, attention_mask=mask)
    print("FULL35B_FORWARD_DONE", round(time.time() - t, 1), "s", tuple(h.shape), flush=True)
    with torch.no_grad():
        logits = core.model.lm_head(h[:, -1, :]).float()
        letter_ids = {L: tok.encode(L, add_special_tokens=False)[0] for L in "ABCD"}
        rows = []
        for i, x in enumerate(items):
            oids = torch.tensor(
                [letter_ids[L] for L in "ABCD"[: len(x["options"])]], device="cuda"
            )
            pr = torch.softmax(logits[i, oids], -1)
            pred = int(pr.argmax().item())
            ans = ord(x["answer"]) - 65
            rows.append(
                {
                    "id": x["id"],
                    "category": args.category,
                    "answer": x["answer"],
                    "pred": "ABCD"[pred],
                    "correct": pred == ans,
                    "p_correct": float(pr[ans].item()),
                    "n_options": len(x["options"]),
                }
            )
    fs = summ(rows)
    print("FULL35B", args.category.upper(), json.dumps(fs), flush=True)
    top24 = json.load(
        open("results/minimal_core/qwen4_35b_core_triad.json", encoding="utf-8")
    )["top24_base"]["results"]
    trs = [
        {"correct": r["correct"], "p_correct": r["p_correct"]}
        for r in top24
        if r["category"] == args.category
    ]
    ts = summ(trs)
    print("TOP24", args.category.upper(), json.dumps(ts), flush=True)
    outpath = Path(f"results/minimal_core/full35b_{args.category}20_stream.json")
    outpath.write_text(
        json.dumps(
            {
                "full35b_summary": fs,
                "full35b_results": rows,
                "top24_same_20_summary": ts,
                "batch_shape": list(ids.shape),
                "forward_seconds": time.time() - t,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("WROTE", outpath, flush=True)
    core.close()


if __name__ == "__main__":
    main()
