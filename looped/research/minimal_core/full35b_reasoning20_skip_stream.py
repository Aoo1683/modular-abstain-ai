"""Full Qwen4-35B reasoning20 with early block0 (layers 0-3) skipped."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path("research/qwen4_core").resolve()))
from stream_forward import StreamedQwen4Core


def main():
    tok = AutoTokenizer.from_pretrained(
        r"C:\looped\models\ecore4b_qwen4core_top24", trust_remote_code=True
    )
    tok.padding_side = "left"
    items = [
        x
        for x in json.load(
            open("research/minimal_core/data/probe_triad.json", encoding="utf-8")
        )["items"]
        if x["category"] == "reasoning"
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
    print("batch", tuple(ids.shape), "mask", int(mask.sum()), flush=True)
    core = StreamedQwen4Core(r"D:\cale_weights\qwen4_35b", device="cuda")
    skip = [0, 1, 2, 3]
    handles = []
    for i in skip:
        handles.append(core.model.model.layers[i].register_forward_hook(lambda m, a, o: a[0]))
    t = time.time()
    h = core.forward(ids, attention_mask=mask)
    for hd in handles:
        hd.remove()
    print("SKIP0_REASONING20_FORWARD_DONE", round(time.time() - t, 1), "s", flush=True)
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
                    "category": "reasoning",
                    "answer": x["answer"],
                    "pred": "ABCD"[pred],
                    "correct": pred == ans,
                    "p_correct": float(pr[ans].item()),
                    "n_options": len(x["options"]),
                }
            )
    s = {
        "n": 20,
        "accuracy": sum(r["correct"] for r in rows) / 20,
        "p_correct": sum(r["p_correct"] for r in rows) / 20,
    }
    print("SKIP0_REASONING20", json.dumps(s), flush=True)
    Path("results/minimal_core/full35b_reasoning20_skip0.json").write_text(
        json.dumps(
            {"skip_layers": skip, "summary": s, "results": rows, "batch_shape": list(ids.shape)},
            indent=2,
        ),
        encoding="utf-8",
    )
    print("WROTE", flush=True)
    core.close()


if __name__ == "__main__":
    main()
