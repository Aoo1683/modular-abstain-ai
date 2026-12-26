"""Sanity check: left-padded batch streaming equals individual streaming."""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path("research/qwen4_core").resolve()))
from stream_forward import StreamedQwen4Core

tok = AutoTokenizer.from_pretrained(
    r"C:\looped\models\ecore4b_qwen4core_top24", trust_remote_code=True
)
tok.padding_side = "left"
data = json.loads(
    Path("research/minimal_core/data/probe_triad.json").read_text(encoding="utf-8")
)
items = [x for x in data["items"] if x["category"] == "language"][:3]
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
core = StreamedQwen4Core(r"D:\cale_weights\qwen4_35b", device="cuda", max_layers=2)
with torch.no_grad():
    hb = core.forward(ids, attention_mask=mask)[:, -1, :]
    hs = []
    for i in range(len(items)):
        one = ids[i][mask[i].bool()].unsqueeze(0)
        hs.append(core.forward(one)[:, -1, :])
    hs = torch.cat(hs, 0)
    d = (hb.float() - hs.float()).abs()
    print("DIFF max", float(d.max()), "mean", float(d.mean()), "shape", tuple(hb.shape))
core.close()
