"""Full Qwen4-35B PLE-off baseline on all 20 reasoning triad items."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path("research/qwen4_core").resolve()))
from stream_forward import StreamedQwen4Core


def summarize(rows):
    n = len(rows)
    return {
        "n": n,
        "accuracy": sum(r["correct"] for r in rows) / n if n else None,
        "p_correct": sum(r["p_correct"] for r in rows) / n if n else None,
    }


def main():
    tok = AutoTokenizer.from_pretrained(
        r"C:\looped\models\ecore4b_qwen4core_top24", trust_remote_code=True
    )
    tok.padding_side = "left"
    items = json.load(
        open("research/minimal_core/data/probe_triad.json", encoding="utf-8")
    )["items"]
    items = [x for x in items if x["category"] == "reasoning"]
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
    print("batch", tuple(ids.shape), "mask sum", int(mask.sum()), flush=True)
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
            p = torch.softmax(logits[i, oids], -1)
            pred = int(p.argmax().item())
            ans = ord(x["answer"]) - 65
            rows.append(
                {
                    "id": x["id"],
                    "category": "reasoning",
                    "answer": x["answer"],
                    "pred": "ABCD"[pred],
                    "correct": pred == ans,
                    "p_correct": float(p[ans].item()),
                    "n_options": len(x["options"]),
                }
            )
    fs = summarize(rows)
    print("FULL35B_REASONING20", json.dumps(fs), flush=True)
    top24 = json.load(
        open("results/minimal_core/qwen4_35b_core_triad.json", encoding="utf-8")
    )["top24_base"]["results"]
    trs = [
        {"correct": r["correct"], "p_correct": r["p_correct"]}
        for r in top24
        if r["category"] == "reasoning"
    ]
    ts = summarize(trs)
    print("TOP24_REASONING20", json.dumps(ts), flush=True)
    out = {
        "full35b_summary": fs,
        "full35b_results": rows,
        "top24_same_20_summary": ts,
        "batch_shape": list(ids.shape),
        "forward_seconds": time.time() - t,
    }
    Path("results/minimal_core/full35b_reasoning20_stream.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print("WROTE results/minimal_core/full35b_reasoning20_stream.json", flush=True)
    core.close()


if __name__ == "__main__":
    main()
