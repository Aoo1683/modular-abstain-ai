"""Evaluate oversized Qwen4 cores (e.g. top-48, 8.82B BF16) with CPU offload."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
sys.path.insert(0, str(Path("research/qwen4_core").resolve()))
sys.path.insert(0, str(Path("research/minimal_core").resolve()))
from eval_triad import score_items, summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=r"C:\looped\models\ecore4b_qwen4core_top48")
    p.add_argument("--out", default="results/qwen4_core/top48_triad.json")
    p.add_argument("--n-per-category", type=int, default=12)
    p.add_argument("--vram-gib", type=int, default=14)
    p.add_argument("--batch-size", type=int, default=1)
    args = p.parse_args()
    data = json.loads(
        Path("research/minimal_core/data/probe_triad.json").read_text(encoding="utf-8")
    )
    items = []
    for cat in ["reasoning", "commonsense", "language"]:
        items.extend([x for x in data["items"] if x["category"] == cat][: args.n_per_category])
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(args.model)
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    print("loading", args.model, "with CPU offload...", flush=True)
    t0 = time.time()
    model = Qwen4MoeForCausalLM.from_pretrained(
        args.model,
        config=cfg,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="auto",
        max_memory={0: f"{args.vram_gib}GiB", "cpu": "30GiB"},
    )
    model.eval()
    try:
        model.reset_kernels()
    except Exception:
        pass
    print("loaded", round(time.time() - t0, 1), "s", flush=True)
    from collections import Counter
    devs = Counter(str(p.device) for p in model.parameters())
    print("device counts", dict(devs), flush=True)
    t = time.time()
    results = score_items(model, tok, items, args.batch_size)
    summary = summarize(results)
    print("TRIAD_SUBSET", summary, "time", round(time.time() - t, 1), flush=True)
    out = {
        "model": args.model,
        "n_per_category": args.n_per_category,
        "summary": summary,
        "results": results,
        "device_counts": dict(devs),
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
