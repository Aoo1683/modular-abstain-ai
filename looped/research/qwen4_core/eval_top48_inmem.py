"""Assemble top-48 Qwen4 core on CPU and evaluate it in-memory with accelerate offload.

Saving the 8.8B CPU state via save_pretrained hit a reproducible Windows
access violation (also at D:, with plenty of free space/RAM), so this script
keeps everything in process and dispatches part of the model to CPU.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
from accelerate import dispatch_model, infer_auto_device_map
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding
from transformers.utils import logging as hf_logging

from build_pruned_core import CheckpointReader, select_experts
from stream_forward import checkpoint_key

hf_logging.set_verbosity_error()
sys.path.insert(0, str(Path("research/qwen4_core").resolve()))
sys.path.insert(0, str(Path("research/minimal_core").resolve()))
from eval_triad import score_items, summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=r"D:\cale_weights\qwen4_35b")
    p.add_argument("--topk", type=int, default=48)
    p.add_argument("--tokenizer", default=r"C:\looped\models\ecore4b_qwen4core_top24")
    p.add_argument("--out", default="results/qwen4_core/top48_triad_inmem.json")
    p.add_argument("--n-per-category", type=int, default=12)
    p.add_argument("--vram-gib", type=int, default=14)
    p.add_argument("--batch-size", type=int, default=1)
    args = p.parse_args()
    t0 = time.time()
    cal = torch.load(
        "research/qwen4_core/router_calibration.pt", map_location="cpu", weights_only=False
    )
    selected, meta = select_experts(cal, args.topk)
    outer = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    cfg = copy.deepcopy(outer.text_config)
    cfg.ple_layer_ids = []
    cfg.num_experts = args.topk
    cfg.num_experts_per_tok = min(int(cfg.num_experts_per_tok), args.topk)
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    index = json.loads(
        Path(args.model_path, "model.safetensors.index.json").read_text(encoding="utf-8")
    )["weight_map"]
    reader = CheckpointReader(args.model_path, index)
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(cfg)
    state = {}
    for n, (k, ref) in enumerate(model.state_dict().items()):
        orig = checkpoint_key(k)
        is_gate = k.startswith("model.layers.") and k.endswith(".mlp.gate.weight")
        is_expert = k.startswith("model.layers.") and (
            k.endswith(".mlp.experts.gate_up_proj")
            or k.endswith(".mlp.experts.down_proj")
        )
        if is_gate or is_expert:
            li = int(k.split(".")[2])
            t = reader.get_rows(orig, selected[li])
        else:
            t = reader.get(orig)
        if tuple(t.shape) != tuple(ref.shape):
            raise RuntimeError(f"shape mismatch {k}")
        state[k] = t.to("cpu", dtype=torch.bfloat16).contiguous()
        if n % 200 == 0:
            print("loaded", n, round(time.time() - t0, 1), "s", flush=True)
    print("state built", round(time.time() - t0, 1), "s", flush=True)
    model.load_state_dict(state, assign=True)
    del state
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(cfg).to("cpu")
    model.eval()
    print("dispatching...", flush=True)
    t = time.time()
    device_map = infer_auto_device_map(
        model,
        max_memory={0: f"{args.vram_gib}GiB", "cpu": "30GiB"},
        no_split_module_classes=["Qwen4MoeTextDecoderLayer"],
        dtype=torch.bfloat16,
    )
    model = dispatch_model(model, device_map=device_map, offload_buffers=False)
    print("dispatched in", round(time.time() - t, 1), "s; map entries", len(device_map), flush=True)
    from collections import Counter
    print("devices", dict(Counter(str(p.device) for p in model.parameters())), flush=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    data = json.loads(
        Path("research/minimal_core/data/probe_triad.json").read_text(encoding="utf-8")
    )
    items = []
    for cat in ["reasoning", "commonsense", "language"]:
        items.extend([x for x in data["items"] if x["category"] == cat][: args.n_per_category])
    t = time.time()
    results = score_items(model, tok, items, args.batch_size)
    s = summarize(results)
    print("TRIAD_SUBSET top48", s, "time", round(time.time() - t, 1), flush=True)
    Path(args.out).write_text(
        json.dumps(
            {
                "model": f"Qwen4-35B top-{args.topk} usage-selected, in-memory CPU offload",
                "selection_meta": meta,
                "n_per_category": args.n_per_category,
                "summary": s,
                "results": results,
                "device_map": device_map,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
