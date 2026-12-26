"""One/several router-only gradient steps for the top-24 Qwen4 core (probe)."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from transformers import AutoConfig, Qwen4MoeForCausalLM
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seq", type=int, default=32)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--checkpointing", action="store_true")
    p.add_argument("--lr", type=float, default=1e-4)
    args = p.parse_args()
    path = Path(r"C:\looped\models\ecore4b_qwen4core_top24")
    cfg = AutoConfig.from_pretrained(path)
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    print("loading...", flush=True)
    t0 = time.time()
    model = Qwen4MoeForCausalLM.from_pretrained(
        path, config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda")
    print(
        f"loaded {time.time()-t0:.1f}s alloc={torch.cuda.memory_allocated()/1e9:.2f}GB",
        flush=True,
    )
    try:
        model.reset_kernels()
        print("kernels reset (use torch fallbacks)", flush=True)
    except Exception:
        pass
    for name, par in model.named_parameters():
        par.requires_grad_(("mlp.gate.weight" in name) or ("mlp.shared_expert_gate.weight" in name))
    trainable = [par for par in model.parameters() if par.requires_grad]
    print("trainable params", sum(x.numel() for x in trainable), flush=True)
    if args.checkpointing:
        model.gradient_checkpointing_enable()
        print("gradient checkpointing enabled", flush=True)
    model.train()
    opt = torch.optim.AdamW(trainable, lr=args.lr, foreach=False)
    ids = torch.randint(100, 30000, (1, args.seq + 1), device="cuda")
    for step in range(args.steps):
        t = time.time()
        logits = model(
            input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False
        ).logits
        print(f"step {step} forward {time.time()-t:.1f}s alloc={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.shape[-1]).float(),
            ids[:, 1:].reshape(-1),
        )
        t = time.time()
        loss.backward()
        print(f"step {step} backward {time.time()-t:.1f}s loss={loss.item():.3f}", flush=True)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        print(f"step {step} done total {time.time()-t:.1f}s alloc={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)
    print("PROBE_OK", flush=True)


if __name__ == "__main__":
    main()
