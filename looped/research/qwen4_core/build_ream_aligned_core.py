"""REAM-style aligned expert merge for Qwen4 top-24.

Components implemented:
  * saliency = calibration usage counts (usage-weighted merge)
  * groups = nearest top-24 representative router row (cosine)
  * neuron alignment = Hungarian assignment between 512 SwiGLU neurons using
    normalized gate+up projection rows; the same permutation is applied to
    gate, up, and the down-projection columns before averaging.

Not implemented (vs full REAM): activation-based pseudo-grouping, exact REAP
output-norm saliency, and their C4+math+code calibration mix.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from transformers import AutoConfig, Qwen4MoeForCausalLM
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding
from transformers.utils import logging as hf_logging

from build_pruned_core import CheckpointReader
from stream_forward import checkpoint_key

hf_logging.set_verbosity_error()
INTER = 512


def unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=r"D:\cale_weights\qwen4_35b")
    p.add_argument("--base", default=r"C:\looped\models\ecore4b_qwen4core_top24")
    p.add_argument("--calibration", default="research/qwen4_core/router_calibration.pt")
    p.add_argument("--out-dir", default=r"C:\looped\models\ecore4b_qwen4core_top24_reamalign")
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    device = torch.device("cuda")
    t0 = time.time()
    base = Path(args.base)
    selection = json.loads((base / "selection.json").read_text(encoding="utf-8"))["selection"]
    counts = torch.load(args.calibration, map_location="cpu", weights_only=False)["counts"].float()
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

    merged_layers = {}
    stats = []
    for li in range(40):
        reps = list(selection[li])
        wg = reader.get(f"model.language_model.layers.{li}.mlp.gate.weight").float()
        wn = unit(wg)
        sims = wn[torch.tensor(reps)] @ wn.T
        bestpos = sims.argmax(0)
        mapping = bestpos.clone()
        mapping[torch.tensor(reps)] = torch.arange(len(reps))
        gu = reader.get(
            f"model.language_model.layers.{li}.mlp.experts.gate_up_proj"
        ).to(device)
        dn = reader.get(
            f"model.language_model.layers.{li}.mlp.experts.down_proj"
        ).to(device)
        gu_m = torch.empty((len(reps), 2 * INTER, 2048), dtype=torch.bfloat16, device=device)
        dn_m = torch.empty((len(reps), 2048, INTER), dtype=torch.bfloat16, device=device)
        c = counts[li]
        pseudo = max(float(c.mean()) * 1e-4, 1e-7)
        wfull = (c + pseudo).to(device)
        group_sizes = []
        aligned_count = 0
        for j, rep in enumerate(reps):
            members = torch.where(mapping == j)[0].to(device)
            group_sizes.append(int(members.numel()))
            ww = wfull[members].float()
            ww = ww / ww.sum()
            # representative is the member equal to rep
            rep_pos = int((members == rep).nonzero()[0].item())
            total_gu = gu[rep].float() * ww[rep_pos]
            total_dn = dn[rep].float() * ww[rep_pos]
            rep_g = unit(gu[rep, :INTER].float())
            rep_u = unit(gu[rep, INTER:].float())
            for k in range(members.numel()):
                e = int(members[k].item())
                if e == rep:
                    continue
                ge = unit(gu[e, :INTER].float())
                ue = unit(gu[e, INTER:].float())
                cost = 1.0 - 0.5 * (ge @ rep_g.T + ue @ rep_u.T)
                rows, cols = linear_sum_assignment(cost.detach().cpu().numpy())
                perm = torch.empty(INTER, dtype=torch.long, device=device)
                perm[torch.tensor(cols, device=device)] = torch.tensor(rows, device=device)
                ag = torch.cat([gu[e, :INTER][perm], gu[e, INTER:][perm]], dim=0).float()
                ad = dn[e][:, perm].float()
                total_gu += ag * ww[k]
                total_dn += ad * ww[k]
                aligned_count += 1
            gu_m[j] = total_gu.to(torch.bfloat16)
            dn_m[j] = total_dn.to(torch.bfloat16)
        stats.append(
            {
                "layer": li,
                "group_size_mean": sum(group_sizes) / len(group_sizes),
                "aligned_experts": aligned_count,
            }
        )
        merged_layers[li] = (gu_m.cpu(), dn_m.cpu())
        del gu, dn, gu_m, dn_m
        torch.cuda.empty_cache()
        print(
            f"aligned-merged layer {li}: groups {len(group_sizes)} aligned {aligned_count} "
            f"elapsed {time.time()-t0:.0f}s",
            flush=True,
        )

    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(cfg)
    meta_state = model.state_dict()
    state_cpu = {}
    for k, ref in meta_state.items():
        orig = checkpoint_key(k)
        if k.startswith("model.layers.") and k.endswith(".mlp.experts.gate_up_proj"):
            li = int(k.split(".")[2])
            t = merged_layers[li][0]
        elif k.startswith("model.layers.") and k.endswith(".mlp.experts.down_proj"):
            li = int(k.split(".")[2])
            t = merged_layers[li][1]
        elif k.startswith("model.layers.") and k.endswith(".mlp.gate.weight"):
            li = int(k.split(".")[2])
            t = reader.get_rows(orig, selection[li])
        else:
            t = reader.get(orig)
        if tuple(t.shape) != tuple(ref.shape):
            raise RuntimeError(f"shape mismatch {k}: {tuple(t.shape)} vs {tuple(ref.shape)}")
        state_cpu[k] = t.to("cpu", dtype=torch.bfloat16).contiguous()
    del merged_layers
    print("state built", round(time.time() - t0, 1), "s", flush=True)
    state_gpu = {}
    for k, ref in meta_state.items():
        state_gpu[k] = state_cpu.pop(k).to(device=device, dtype=torch.bfloat16)
    model.load_state_dict(state_gpu, assign=True)
    del state_gpu
    torch.cuda.empty_cache()
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(cfg).to(device)
    model.eval()
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    if args.save:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out, safe_serialization=True, max_shard_size="4GB")
        (out / "merge_meta.json").write_text(
            json.dumps(
                {
                    "method": "REAM-style aligned merge: router-similarity groups, usage saliency, gate+up Hungarian neuron alignment",
                    "not_implemented": ["activation-based pseudo-grouping", "REAP output-norm saliency", "C4+math+code mix"],
                    "stats": stats,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        # copy tokenizer files from top24 base (has all Qwen4 tokenizer files)
        for src in base.iterdir():
            if src.is_file() and src.suffix in {".json", ".py", ".txt", ".md", ".model"}:
                if src.name in {"config.json", "model.safetensors.index.json"}:
                    continue
                dst = out / src.name
                if not dst.exists():
                    dst.write_bytes(src.read_bytes())
        print("saved", out, flush=True)
    print("REALIGN_OK", flush=True)


if __name__ == "__main__":
    main()
