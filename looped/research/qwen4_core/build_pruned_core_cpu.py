"""Build a usage-selected Qwen4 core entirely on CPU (for K=48, too big for 16GB).

This is the same assembly as build_pruned_core.py but the state dict is built
and saved on CPU; evaluation can then use accelerate CPU offload.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding
from transformers.utils import logging as hf_logging

from build_pruned_core import CheckpointReader, select_experts
from stream_forward import checkpoint_key

hf_logging.set_verbosity_error()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=r"D:\cale_weights\qwen4_35b")
    p.add_argument("--calibration", default="research/qwen4_core/router_calibration.pt")
    p.add_argument("--topk", type=int, default=48)
    p.add_argument("--out-dir", default=r"C:\looped\models\ecore4b_qwen4core_top48")
    p.add_argument("--tokenizer-source", default=r"C:\looped\models\ecore4b_qwen4core_top24")
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    cal = torch.load(args.calibration, map_location="cpu", weights_only=False)
    selected, meta = select_experts(cal, args.topk)
    print("selected top", args.topk, "coverage", meta["coverage_mean"], flush=True)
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
    meta_state = model.state_dict()
    state = {}
    t0 = time.time()
    for n, (k, ref) in enumerate(meta_state.items()):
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
            raise RuntimeError(f"shape mismatch {k}: {tuple(t.shape)} vs {tuple(ref.shape)}")
        state[k] = t.to("cpu", dtype=torch.bfloat16).contiguous()
        if n % 200 == 0:
            print("loaded", n, "/", len(meta_state), round(time.time() - t0, 1), "s", flush=True)
    print("state built", round(time.time() - t0, 1), "s", flush=True)
    model.load_state_dict(state, assign=True)
    del state
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(cfg).to("cpu")
    model.eval()
    total = sum(p.numel() for p in model.parameters())
    print("params", total, total / 1e9, "B", flush=True)
    if args.save:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        t = time.time()
        model.save_pretrained(out, safe_serialization=True, max_shard_size="4GB")
        (out / "selection.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        tok = AutoTokenizer.from_pretrained(args.tokenizer_source, trust_remote_code=True)
        tok.save_pretrained(out)
        for src in Path(args.tokenizer_source).iterdir():
            if src.is_file() and (
                src.suffix in {".py", ".json", ".txt", ".md", ".model"}
                and src.name not in {"config.json", "model.safetensors.index.json"}
            ):
                dst = out / src.name
                if not dst.exists():
                    shutil.copy2(src, dst)
        print("saved", out, "in", round(time.time() - t, 1), "s", flush=True)
    print("BUILD_CPU_OK", flush=True)


if __name__ == "__main__":
    main()
