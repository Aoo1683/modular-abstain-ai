"""Triad evaluation of two top-24 router variants:
  1) top-24 gate with norm_topk_prob=False (no top-8 renormalization)
  2) original 256-way router with dropped experts mapped to the sentinel index
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM

from build_pruned_core import CheckpointReader
from eval_alias_core import AliasedRouter
from stream_forward import checkpoint_key

sys.path.insert(0, str(Path("research/qwen4_core").resolve()))
sys.path.insert(0, str(Path("research/minimal_core").resolve()))
from eval_triad import score_items, summarize


def main():
    target = Path(r"C:\looped\models\ecore4b_qwen4core_top24")
    orig = Path(r"D:\cale_weights\qwen4_35b")
    sel = json.loads((target / "selection.json").read_text(encoding="utf-8"))["selection"]
    tok = AutoTokenizer.from_pretrained(target, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(target)
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    model = Qwen4MoeForCausalLM.from_pretrained(
        target, config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda").eval()
    model.reset_kernels()
    data = json.loads(
        Path("research/minimal_core/data/probe_triad.json").read_text(encoding="utf-8")
    )
    items = data["items"]

    def run(tag):
        t = time.time()
        res = score_items(model, tok, items, 2)
        s = summarize(res)
        print(tag, json.dumps(s), "time", round(time.time() - t, 1), flush=True)
        return {"summary": s, "results": res}

    out = {}
    # Variant 1: no top-8 renormalization on the top-24 gate.
    for layer in model.model.layers:
        layer.mlp.gate.norm_topk_prob = False
    out["top24_norm_topk_prob_false"] = run("UNRENORM")
    for layer in model.model.layers:
        layer.mlp.gate.norm_topk_prob = True

    # Variant 2: original 256-way gate with dropped routes sent to sentinel=24.
    idx = json.loads(
        Path(orig / "model.safetensors.index.json").read_text(encoding="utf-8")
    )["weight_map"]
    reader = CheckpointReader(str(orig), idx)
    for li, layer in enumerate(model.model.layers):
        w = reader.get(f"model.language_model.layers.{li}.mlp.gate.weight").to(
            "cuda", dtype=torch.bfloat16
        )
        mapping = torch.full((256,), 24, dtype=torch.long)
        mapping[torch.tensor(sel[li])] = torch.arange(24)
        layer.mlp.gate = AliasedRouter(
            w, mapping.to("cuda"), top_k=8, mode="sentinel", n_kept=24
        ).to("cuda")
    out["top24_original_router_sentinel_drop"] = run("SENTINEL")
    Path("results/qwen4_core/top24_router_variants_triad.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print("WROTE", flush=True)


if __name__ == "__main__":
    main()
