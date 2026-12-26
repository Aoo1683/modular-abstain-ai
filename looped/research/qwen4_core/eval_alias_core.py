"""Router-preserving expert aliasing for the top-24 Qwen4 core.

Instead of deleting the other 232 experts' router choices, keep the original
256-way router and map each discarded expert to the nearest retained expert
(cosine similarity of router rows).  Expert weights are unchanged; only the
gate module is replaced.  This is a distinct C-plan candidate from hard top-K
pruning.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()


class AliasedRouter(nn.Module):
    def __init__(
        self,
        full_weight: torch.Tensor,
        mapping: torch.Tensor,
        top_k: int,
        mode: str = "alias",
        n_kept: int = 24,
    ):
        super().__init__()
        self.weight = nn.Parameter(full_weight, requires_grad=False)
        self.register_buffer("mapping", mapping.to(torch.long), persistent=True)
        self.top_k = top_k
        self.num_experts = n_kept
        self.hidden_dim = int(full_weight.shape[1])
        self.mode = mode

    def forward(self, hidden_states):
        flat = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(flat, self.weight)
        probs = torch.softmax(logits, dtype=torch.float, dim=-1)
        topv, top_idx = torch.topk(probs, self.top_k, dim=-1)
        topv = topv / topv.sum(dim=-1, keepdim=True)
        mapped = self.mapping[top_idx]
        if self.mode == "sentinel_renorm":
            keep = mapped < self.num_experts
            topv = topv * keep.to(topv.dtype)
            topv = topv / topv.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        return logits, topv.to(logits.dtype), mapped


def make_mapping_from_router(weight: torch.Tensor, kept: list[int]) -> tuple[torch.Tensor, dict]:
    """For each of 256 original experts, choose the closest kept expert."""
    device = weight.device
    w = weight.float()
    wn = F.normalize(w, dim=-1)
    kept_t = torch.tensor(kept, dtype=torch.long, device=device)
    kept_n = wn[kept_t]
    sims = kept_n @ wn.t()  # [K, 256]
    best_pos = sims.argmax(dim=0)  # [256]
    mapping = torch.arange(256, device=device)
    mapping[kept_t] = torch.arange(len(kept), device=device)
    dropped = torch.ones(256, dtype=torch.bool, device=device)
    dropped[kept_t] = False
    mapping[dropped] = best_pos[dropped]
    return mapping.cpu(), {
        "n_dropped_aliased": int(dropped.sum().item()),
        "mean_alias_cosine": float(sims.max(dim=0).values[dropped].mean().item())
        if dropped.any()
        else 1.0,
        "min_alias_cosine": float(sims.max(dim=0).values[dropped].min().item())
        if dropped.any()
        else 1.0,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model",
        default=r"C:\looped\models\ecore4b_qwen4core_top24",
    )
    p.add_argument("--original", default=r"D:\cale_weights\qwen4_35b")
    p.add_argument("--out", default="results/qwen4_core/alias_top24_eval.json")
    p.add_argument("--tokens", type=int, default=48)
    p.add_argument(
        "--mode",
        choices=["alias", "sentinel", "sentinel_renorm"],
        default="alias",
    )
    args = p.parse_args()
    target = Path(args.model)
    original = Path(args.original)
    selection = json.loads((target / "selection.json").read_text(encoding="utf-8"))
    kept_all = selection["selection"]
    cfg = AutoConfig.from_pretrained(target)
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    tokenizer = AutoTokenizer.from_pretrained(target, trust_remote_code=True)
    t0 = time.time()
    model = Qwen4MoeForCausalLM.from_pretrained(
        target, config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda").eval()
    print("loaded top24", round(time.time() - t0, 1), "s", flush=True)
    index = json.loads(
        (original / "model.safetensors.index.json").read_text(encoding="utf-8")
    )["weight_map"]
    sys_path = str(original)
    handles = {}
    alias_stats = []
    for li, layer in enumerate(model.model.layers):
        key = f"model.language_model.layers.{li}.mlp.gate.weight"
        shard = index[key]
        if shard not in handles:
            handles[shard] = safe_open(
                os.path.join(sys_path, shard), framework="pt", device="cpu"
            )
        w = handles[shard].get_tensor(key).to("cuda", dtype=torch.bfloat16)
        if args.mode == "alias":
            mapping, stat = make_mapping_from_router(w, kept_all[li])
        else:
            mapping = torch.full((256,), len(kept_all[li]), dtype=torch.long)
            mapping[torch.tensor(kept_all[li], dtype=torch.long)] = torch.arange(
                len(kept_all[li])
            )
            stat = {"n_dropped_aliased": 232, "mean_alias_cosine": None, "min_alias_cosine": None}
        layer.mlp.gate = AliasedRouter(
            w,
            mapping.to("cuda"),
            top_k=8,
            mode=args.mode,
            n_kept=len(kept_all[li]),
        ).to("cuda")
        stat["layer"] = li
        alias_stats.append(stat)
    print(
        "router replacement mode",
        args.mode,
        flush=True,
    )
    if args.mode == "alias":
        print(
            "router aliasing mean cosine",
            round(sum(x["mean_alias_cosine"] for x in alias_stats) / len(alias_stats), 4),
            "min of min",
            round(min(x["min_alias_cosine"] for x in alias_stats), 4),
            flush=True,
        )
    for h in handles.values():
        try:
            h.__exit__(None, None, None)
        except Exception:
            pass

    def chat_ids(q: str):
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        return torch.tensor([ids], dtype=torch.long, device="cuda")

    gens = []
    for prompt in [
        "What is 17*19? Answer briefly.",
        "Write one short sentence about the sea.",
    ]:
        inp = chat_ids(prompt)
        t = time.time()
        with torch.no_grad():
            out = model.generate(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=args.tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(out[0, inp.shape[1] :], skip_special_tokens=True)
        gens.append(
            {
                "prompt": prompt,
                "text": text,
                "new_tokens": int(out.shape[1] - inp.shape[1]),
                "elapsed_s": time.time() - t,
            }
        )
        print("ALIAS GEN:", text[:500], flush=True)

    # Teacher-forced comparison on the exact 256-token calibration sequence.
    rows = json.loads(
        Path("research/qwen4_core/data/gsm8k_test60.json").read_text(encoding="utf-8")
    )
    import sys
    sys.path.insert(0, str(Path("research/qwen4_core").resolve()))
    from calibrate_routers import build_calibration_ids

    ids, meta = build_calibration_ids(tokenizer, rows, max_tokens=256)
    ids = ids.to("cuda")
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
    import math
    tgt = ids[:, 1:]
    pred_logits = logits[:, :-1, :]
    loss = F.cross_entropy(
        pred_logits.reshape(-1, pred_logits.shape[-1]).float(), tgt.reshape(-1)
    ).item()
    acc = (pred_logits.argmax(-1) == tgt).float().mean().item()
    result = {
        "model": f"ecore4b_qwen4core_top24+{args.mode}",
        "alias_stats": {
            "mode": args.mode,
            "mean_alias_cosine": (
                float(sum(x["mean_alias_cosine"] for x in alias_stats) / len(alias_stats))
                if args.mode == "alias"
                else None
            ),
            "min_alias_cosine": (
                float(min(x["min_alias_cosine"] for x in alias_stats))
                if args.mode == "alias"
                else None
            ),
            "per_layer": alias_stats,
        },
        "generations": gens,
        "teacher_forced": {
            "tokens": int(ids.shape[1]),
            "loss": loss,
            "perplexity": math.exp(loss),
            "next_token_accuracy": acc,
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"ALIAS_METRICS loss={loss:.3f} ppl={math.exp(loss):.2f} acc={acc:.3f} -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
