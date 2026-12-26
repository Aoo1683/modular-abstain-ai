"""Measure the full Qwen4-35B PLE-off core on a short triad subset with
layer-streaming, and compare with the already-measured top-24 core on the
same items.

Uses the shortest 5 prompts per category (15 total) so the single batched
streaming pass is computationally feasible on the 16GB GPU.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path("research/qwen4_core").resolve()))
from stream_forward import StreamedQwen4Core


def summarize_rows(rows):
    out = {}
    for cat in ["reasoning", "commonsense", "language"]:
        rr = [r for r in rows if r["category"] == cat]
        out[cat] = {
            "n": len(rr),
            "accuracy": sum(r["correct"] for r in rr) / len(rr) if rr else None,
            "p_correct": sum(r["p_correct"] for r in rr) / len(rr) if rr else None,
        }
    return out


def main():
    tok = AutoTokenizer.from_pretrained(
        r"C:\looped\models\ecore4b_qwen4core_top24", trust_remote_code=True
    )
    tok.padding_side = "left"
    data = json.loads(
        Path("research/minimal_core/data/probe_triad.json").read_text(encoding="utf-8")
    )
    # choose the 5 shortest (chat-formatted) prompts in each category
    chosen = []
    for cat in ["reasoning", "commonsense", "language"]:
        cat_items = [x for x in data["items"] if x["category"] == cat]
        sized = []
        for x in cat_items:
            text = tok.apply_chat_template(
                [{"role": "user", "content": x["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            sized.append((len(tok.encode(text, add_special_tokens=False)), x, text))
        sized.sort(key=lambda z: z[0])
        for n, x, text in sized[:5]:
            chosen.append({"item": x, "chat_text": text, "token_len": n})
    print(
        "chosen token lengths",
        [(c["item"]["category"], c["token_len"]) for c in chosen],
        flush=True,
    )
    texts = [c["chat_text"] for c in chosen]
    enc = tok(texts, padding=True, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].cuda()
    attention_mask = enc["attention_mask"].cuda()
    print("batch", tuple(input_ids.shape), "mask sum", int(attention_mask.sum()), flush=True)

    print("loading streamed full core...", flush=True)
    t0 = time.time()
    core = StreamedQwen4Core(r"D:\cale_weights\qwen4_35b", device="cuda")
    print("streamer ready", round(time.time() - t0, 1), "s", flush=True)
    t = time.time()
    h = core.forward(input_ids, attention_mask=attention_mask)
    print(
        "FULL35B_FORWARD_DONE", round(time.time() - t, 1), "s hidden",
        tuple(h.shape), h.dtype, flush=True,
    )
    with torch.no_grad():
        last = h[:, -1, :]
        letter_ids = {L: tok.encode(L, add_special_tokens=False)[0] for L in "ABCD"}
        logits = core.model.lm_head(last).float()
        rows = []
        for i, c in enumerate(chosen):
            x = c["item"]
            ids = torch.tensor([letter_ids[L] for L in "ABCD"[: len(x["options"])]], device="cuda")
            p = torch.softmax(logits[i, ids], -1)
            pred = int(p.argmax().item())
            ans = ord(x["answer"]) - 65
            rows.append(
                {
                    "id": x["id"],
                    "category": x["category"],
                    "answer": x["answer"],
                    "pred": "ABCD"[pred],
                    "correct": pred == ans,
                    "p_correct": float(p[ans].item()),
                    "n_options": len(x["options"]),
                    "token_len": c["token_len"],
                }
            )
    fs = summarize_rows(rows)
    print("FULL35B_SUMMARY", json.dumps(fs), flush=True)
    # top-24 same-item reference from saved per-item results
    top24 = json.load(open("results/minimal_core/qwen4_35b_core_triad.json"))[
        "top24_base"
    ]["results"]
    chosen_ids = {c["item"]["id"] for c in chosen}
    toprows = []
    for r in top24:
        if r["id"] in chosen_ids:
            toprows.append(
                {
                    "id": r["id"],
                    "category": r["category"],
                    "answer": r["answer"],
                    "correct": r["correct"],
                    "p_correct": r["p_correct"],
                    "n_options": r["n_options"],
                }
            )
    ts = summarize_rows(toprows)
    print("TOP24_SAME_SUBSET", json.dumps(ts), flush=True)
    out = {
        "description": "shortest-5-per-category triplet; full Qwen4-35B PLE-off layer-streamed; top24 same items",
        "full35b_summary": fs,
        "full35b_results": rows,
        "top24_same_subset_summary": ts,
        "top24_same_subset_results": toprows,
        "batch_shape": list(input_ids.shape),
        "forward_seconds": time.time() - t,
    }
    Path("results/minimal_core/full35b_triad_stream.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print("WROTE results/minimal_core/full35b_triad_stream.json", flush=True)
    core.close()


if __name__ == "__main__":
    main()
