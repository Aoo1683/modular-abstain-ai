"""Sweep a temperature on the pruned top-24 router logits.

This is a parameter-free attempt at router calibration after expert pruning.
For every T we multiply the 24-way router logits by T, take top-8, normalise
the top-8 weights, and measure teacher-forced loss on two 256-token texts.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
sys.path.insert(0, str(Path("research/qwen4_core").resolve()))
from calibrate_routers import build_calibration_ids


class ScaledRouter(nn.Module):
    def __init__(self, weight: torch.Tensor, scale: float, top_k: int = 8):
        super().__init__()
        self.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)
        self.scale = float(scale)
        self.top_k = top_k
        self.num_experts = int(weight.shape[0])
        self.hidden_dim = int(weight.shape[1])

    def forward(self, hidden_states):
        flat = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(flat, self.weight) * self.scale
        probs = torch.softmax(logits, dtype=torch.float, dim=-1)
        topv, idx = torch.topk(probs, self.top_k, dim=-1)
        topv = topv / topv.sum(-1, keepdim=True)
        return logits, topv.to(logits.dtype), idx


def main() -> None:
    target = Path(r"C:\looped\models\ecore4b_qwen4core_top24")
    data = Path("research/qwen4_core/data/gsm8k_test60.json")
    tokenizer = AutoTokenizer.from_pretrained(target, trust_remote_code=True)
    rows = json.loads(data.read_text(encoding="utf-8"))
    # rows 0-1 were used for expert selection. rows 3-4 are a second text
    # (never used for selecting experts) for checking the temperature result.
    cal_ids, _ = build_calibration_ids(tokenizer, rows[:2], max_tokens=256)
    val_ids, _ = build_calibration_ids(tokenizer, rows[3:5], max_tokens=256)
    cfg = AutoConfig.from_pretrained(target)
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    t0 = time.time()
    model = Qwen4MoeForCausalLM.from_pretrained(
        target, config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda").eval()
    print("loaded", round(time.time() - t0, 1), "s", flush=True)
    original_weights = [
        layer.mlp.gate.weight.detach().clone() for layer in model.model.layers
    ]

    def measure(ids: torch.Tensor) -> tuple[float, float]:
        ids = ids.to("cuda")
        with torch.no_grad():
            logits = model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                use_cache=False,
            ).logits
        p = logits[:, :-1, :]
        tgt = ids[:, 1:]
        loss = F.cross_entropy(
            p.reshape(-1, p.shape[-1]).float(), tgt.reshape(-1)
        ).item()
        acc = (p.argmax(-1) == tgt).float().mean().item()
        return loss, acc

    results = []
    for T in [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
        for i, layer in enumerate(model.model.layers):
            layer.mlp.gate = ScaledRouter(original_weights[i].to("cuda"), T).to("cuda")
        cal_loss, cal_acc = measure(cal_ids)
        val_loss, val_acc = measure(val_ids)
        rec = {
            "temperature": T,
            "cal_loss": cal_loss,
            "cal_perplexity": math.exp(cal_loss),
            "cal_accuracy": cal_acc,
            "val_loss": val_loss,
            "val_perplexity": math.exp(val_loss),
            "val_accuracy": val_acc,
        }
        results.append(rec)
        print(
            f"T={T:4.2f} cal_loss={cal_loss:.3f} ppl={math.exp(cal_loss):.1f} "
            f"acc={cal_acc:.3f} | val_loss={val_loss:.3f} acc={val_acc:.3f}",
            flush=True,
        )
    out = {"model": str(target), "results": results}
    Path("results/qwen4_core/router_scale_sweep.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print("WROTE results/qwen4_core/router_scale_sweep.json", flush=True)


if __name__ == "__main__":
    main()
