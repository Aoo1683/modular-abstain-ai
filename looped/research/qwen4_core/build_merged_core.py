"""REAM-inspired usage-weighted expert merging for the Qwen4-35B top-24 core.

Simplification (reported honestly in the docs): groups are formed by nearest
router-row direction to the top-24 representatives; the expert weights of
each group are merged by usage-weighted average.  We do not implement REAM's
activation-based pseudo-grouping or neuron alignment/permutation, and we do
not use full REAM training data.  This is still a distinct experiment from
hard pruning: dropped experts contribute their weights, not just an alias.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding
from transformers.utils import logging as hf_logging

from build_pruned_core import CheckpointReader
from stream_forward import checkpoint_key

hf_logging.set_verbosity_error()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=r"D:\cale_weights\qwen4_35b")
    p.add_argument("--base", default=r"C:\looped\models\ecore4b_qwen4core_top24")
    p.add_argument(
        "--calibration", default="research/qwen4_core/router_calibration.pt"
    )
    p.add_argument(
        "--out-dir", default=r"C:\looped\models\ecore4b_qwen4core_top24_reamavg"
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    device = torch.device(args.device)
    t_start = time.time()
    base = Path(args.base)
    selection = json.loads((base / "selection.json").read_text(encoding="utf-8"))[
        "selection"
    ]
    cal = torch.load(args.calibration, map_location="cpu", weights_only=False)
    counts = cal["counts"].float()
    index = json.loads(
        Path(args.model_path, "model.safetensors.index.json").read_text(encoding="utf-8")
    )["weight_map"]
    reader = CheckpointReader(args.model_path, index)
    outer = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    cfg = copy.deepcopy(outer.text_config)
    cfg.ple_layer_ids = []
    cfg.num_experts = len(selection[0])
    cfg.num_experts_per_tok = min(int(cfg.num_experts_per_tok), cfg.num_experts)
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(cfg)
    meta_state = model.state_dict()
    state_cpu = {}
    merged_down = {}
    merge_stats = []

    for n, (k, ref) in enumerate(meta_state.items()):
        orig_key = checkpoint_key(k)
        if orig_key not in index:
            raise KeyError(f"missing checkpoint key {orig_key}")
        is_gate = k.startswith("model.layers.") and k.endswith(".mlp.gate.weight")
        is_expert = k.startswith("model.layers.") and (
            k.endswith(".mlp.experts.gate_up_proj")
            or k.endswith(".mlp.experts.down_proj")
        )
        if is_gate:
            li = int(k.split(".")[2])
            t = reader.get_rows(orig_key, selection[li])
        elif is_expert:
            li = int(k.split(".")[2])
            if k.endswith(".mlp.experts.gate_up_proj"):
                expert_key = f"model.language_model.layers.{li}.mlp.experts.gate_up_proj"
                gate_key = f"model.language_model.layers.{li}.mlp.gate.weight"
                W = reader.get(gate_key).float()
                reps = torch.tensor(selection[li], dtype=torch.long)
                Wn = F.normalize(W, dim=1)
                sims = Wn[reps] @ Wn.T  # 24 x 256
                bestpos = sims.argmax(dim=0)
                mapping = bestpos.clone()
                mapping[reps] = torch.arange(len(reps))
                # usage weights; add tiny pseudo-count for unused experts
                c = counts[li]
                pseudo = max(float(c.mean()) * 1e-4, 1e-7)
                wfull = c + pseudo
                mapping_d = mapping.to(device)
                wfull_d = wfull.to(device)
                # group members contribute in proportion to usage; if a group is all zero, uniform.
                gu = reader.get(expert_key).to(device)
                dn = reader.get(
                    f"model.language_model.layers.{li}.mlp.experts.down_proj"
                ).to(device)
                gu_m = torch.empty(
                    (len(reps),) + tuple(gu.shape[1:]), dtype=torch.bfloat16, device=device
                )
                dn_m = torch.empty(
                    (len(reps),) + tuple(dn.shape[1:]), dtype=torch.bfloat16, device=device
                )
                sizes = []
                coss = []
                for j in range(len(reps)):
                    m = mapping_d == j
                    sizes.append(int(m.sum()))
                    coss.append(float(sims[j, mapping == j].mean()))
                    ww = wfull_d[m].float()
                    ww = ww / ww.sum()
                    gu_m[j] = (gu[m].float() * ww[:, None, None]).sum(0).to(torch.bfloat16)
                    dn_m[j] = (dn[m].float() * ww[:, None, None]).sum(0).to(torch.bfloat16)
                del gu, dn
                torch.cuda.empty_cache()
                merge_stats.append(
                    {
                        "layer": li,
                        "cluster_sizes_mean": sum(sizes) / len(sizes),
                        "cluster_sizes_min": min(sizes),
                        "cluster_sizes_max": max(sizes),
                        "mean_router_cosine_to_rep": sum(coss) / len(coss),
                        "min_router_cosine_to_rep": min(coss),
                    }
                )
                merged_down[li] = dn_m
                print(
                    f"merged layer {li} experts: size mean {sum(sizes)/len(sizes):.1f} "
                    f"cos {sum(coss)/len(coss):.3f}",
                    flush=True,
                )
                t = (
                    gu_m
                    if k.endswith(".mlp.experts.gate_up_proj")
                    else dn_m
                )
            else:
                # down_proj is filled when gate_up_proj of the same layer is processed.
                t = merged_down.pop(li)
        else:
            t = reader.get(orig_key)
        if tuple(t.shape) != tuple(ref.shape):
            raise RuntimeError(f"shape mismatch {k}: {tuple(t.shape)} vs {tuple(ref.shape)}")
        state_cpu[k] = t.to("cpu", dtype=torch.bfloat16).contiguous()
        if n % 200 == 0:
            print(f"filled {n}/{len(meta_state)} tensors", round(time.time() - t_start, 1), "s", flush=True)

    # The processing above relies on ordering; ensure every expert tensor exists.
    # (The fused gate_up is followed by down_proj in the state dict order, so the
    # stash must be set before down_proj uses it.)

    print("state built on CPU", round(time.time() - t_start, 1), "s", flush=True)
    # Move the state to CUDA (same as the hard-prune builder, but now with merged experts).
    state_gpu = {}
    for k, ref in meta_state.items():
        state_gpu[k] = state_cpu.pop(k).to(device=device, dtype=torch.bfloat16)
    model.load_state_dict(state_gpu, assign=True)
    del state_gpu
    torch.cuda.empty_cache()
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(cfg).to(device)
    model.eval()
    total = sum(p.numel() for p in model.parameters())
    print("merged params", total, f"({total/1e9:.3f}B)", "GPU", round(torch.cuda.memory_allocated()/1e9, 2), flush=True)
    # smoke-free evaluation is left to the caller; save first
    if args.save:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir, safe_serialization=True, max_shard_size="4GB")
        (out_dir / "merge_meta.json").write_text(
            json.dumps(
                {
                    "method": "usage-weighted expert merging, nearest-router-row groups (REAM-inspired, simplified)",
                    "base_top24_selection": "models/ecore4b_qwen4core_top24/selection.json",
                    "calibration": args.calibration,
                    "stats": merge_stats,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
        tok.save_pretrained(out_dir)
        for name in [
            "tokenizer.json", "merges.txt", "vocab.json", "tokenization_qwen4.py",
            "encoding_qwen4.py", "qwen4_detector.py", "README-tokenizer.md",
            "tiktoken.model",
        ]:
            src = base / name
            if src.exists() and not (out_dir / name).exists():
                (out_dir / name).write_bytes(src.read_bytes())
        print("saved", out_dir, flush=True)
    print("BUILD_MERGED_OK", flush=True)


if __name__ == "__main__":
    main()
