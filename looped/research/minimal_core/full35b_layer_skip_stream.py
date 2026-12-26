"""Streaming block-skip causal ablation on the full Qwen4-35B PLE-off core.

Evaluates the same shortest-5-per-category subset as full35b_triad_stream.py
under selected skipped layers.  Each skip hook replaces a layer output with
its input (after the layer has executed; the layer streaming lifecycle is
unchanged)."""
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


def parse_layers(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


def summ(rows):
    result = {}
    for cat in ["reasoning", "commonsense", "language"]:
        rr = [r for r in rows if r["category"] == cat]
        result[cat] = {
            "n": len(rr),
            "accuracy": sum(r["correct"] for r in rr) / len(rr),
            "p_correct": sum(r["p_correct"] for r in rr) / len(rr),
        }
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip", required=True, help="e.g. 0-3 or 24-27")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    skip = parse_layers(args.skip)
    tok = AutoTokenizer.from_pretrained(
        r"C:\looped\models\ecore4b_qwen4core_top24", trust_remote_code=True
    )
    tok.padding_side = "left"
    data = json.loads(
        Path("research/minimal_core/data/probe_triad.json").read_text(encoding="utf-8")
    )
    baseline = json.load(
        open("results/minimal_core/full35b_triad_stream.json", encoding="utf-8")
    )
    chosen_ids = [r["id"] for r in baseline["full35b_results"]]
    by_id = {x["id"]: x for x in data["items"]}
    items = [by_id[i] for i in chosen_ids]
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
    print("skip", skip, "batch", tuple(ids.shape), "mask", int(mask.sum()), flush=True)
    t0 = time.time()
    core = StreamedQwen4Core(r"D:\cale_weights\qwen4_35b", device="cuda")
    print("streamer ready", round(time.time() - t0, 1), "s", flush=True)
    handles = []
    for i in skip:
        handles.append(core.model.model.layers[i].register_forward_hook(lambda m, a, out: a[0]))
    t = time.time()
    h = core.forward(ids, attention_mask=mask)
    for hd in handles:
        hd.remove()
    print("SKIP_FORWARD_DONE", skip, round(time.time() - t, 1), "s", flush=True)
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
                    "category": x["category"],
                    "answer": x["answer"],
                    "pred": "ABCD"[pred],
                    "correct": pred == ans,
                    "p_correct": float(pr[ans].item()),
                    "n_options": len(x["options"]),
                }
            )
    s = summ(rows)
    print("SKIP_SUMMARY", skip, json.dumps(s), flush=True)
    outpath = Path(
        args.out
        if args.out
        else f"results/minimal_core/full35b_skip_{args.skip.replace(',', '_').replace('-', '_')}.json"
    )
    outpath.write_text(
        json.dumps(
            {"skip_layers": skip, "summary": s, "results": rows, "batch_shape": list(ids.shape)},
            indent=2,
        ),
        encoding="utf-8",
    )
    print("WROTE", outpath, flush=True)
    core.close()


if __name__ == "__main__":
    main()
