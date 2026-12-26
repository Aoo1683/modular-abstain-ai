"""LoRA-style adapter recovery of the top-24 Qwen4 core (no distillation).

The frozen 5.805B top-24 model gets small trainable low-rank adapters on all
nn.Linear modules except lm_head.  Only next-token cross-entropy on GSM8K
train-split gold rationales is used (no teacher logits, no generated data).
"""
from __future__ import annotations

import argparse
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


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        dt = base.weight.dtype
        dev = base.weight.device
        self.lora_A = nn.Parameter(
            torch.randn(rank, base.in_features, device=dev, dtype=dt) * 0.01
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank, device=dev, dtype=dt)
        )
        self.scaling = alpha / rank

    def forward(self, x):
        out = self.base(x)
        return out + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling


def add_lora(model: nn.Module, rank: int, alpha: float) -> list[str]:
    targets = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and name != "lm_head":
            targets.append(name)
    # Replace children in-place after gathering names.
    for name in targets:
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        old = getattr(parent, attr)
        setattr(parent, attr, LoRALinear(old, rank=rank, alpha=alpha))
    return targets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--train-tokens", type=int, default=32768)
    p.add_argument(
        "--train-data", default="research/qwen4_core/data/gsm8k_train200.json"
    )
    p.add_argument("--out", default="results/qwen4_core/top24_lora_r8.json")
    p.add_argument("--save-adapters", default="results/qwen4_core/top24_lora_r8_adapters.pt")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    target = Path(r"C:\looped\models\ecore4b_qwen4core_top24")
    tokenizer = AutoTokenizer.from_pretrained(target, trust_remote_code=True)
    train_rows = json.loads(Path(args.train_data).read_text(encoding="utf-8"))
    test_rows = json.loads(
        Path("research/qwen4_core/data/gsm8k_test60.json").read_text(encoding="utf-8")
    )
    train_ids, meta = build_calibration_ids(
        tokenizer, train_rows, max_tokens=args.train_tokens
    )
    cal_ids, _ = build_calibration_ids(tokenizer, test_rows[:2], max_tokens=256)
    val_ids, _ = build_calibration_ids(tokenizer, test_rows[3:5], max_tokens=256)
    print("token lengths", train_ids.shape, cal_ids.shape, val_ids.shape, "meta", meta, flush=True)

    cfg = AutoConfig.from_pretrained(target)
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    t0 = time.time()
    model = Qwen4MoeForCausalLM.from_pretrained(
        target, config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda")
    model.reset_kernels()
    print("loaded", round(time.time() - t0, 1), "s", flush=True)
    targets = add_lora(model, args.rank, args.alpha)
    # Wrap all base params frozen; only LoRA params trainable.
    for name, par in model.named_parameters():
        par.requires_grad_(("lora_A" in name) or ("lora_B" in name))
    trainable = [par for par in model.parameters() if par.requires_grad]
    print(
        "LoRA targets", len(targets), "trainable params", sum(x.numel() for x in trainable),
        "alloc GB", round(torch.cuda.memory_allocated() / 1e9, 2), flush=True,
    )
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, foreach=False)
    g = torch.Generator().manual_seed(args.seed + 321)

    @torch.no_grad()
    def evaluate(ids):
        was = model.training
        model.eval()
        ids = ids.to("cuda")
        logits = model(
            input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False
        ).logits
        pr = logits[:, :-1, :]
        tgt = ids[:, 1:]
        loss = F.cross_entropy(
            pr.reshape(-1, pr.shape[-1]).float(), tgt.reshape(-1)
        ).item()
        acc = (pr.argmax(-1) == tgt).float().mean().item()
        if was:
            model.train()
        return {"loss": loss, "perplexity": math.exp(loss), "accuracy": acc}

    before = {"cal": evaluate(cal_ids), "val": evaluate(val_ids)}
    print("BEFORE", json.dumps(before), flush=True)
    max_start = train_ids.shape[1] - args.seq_len - 1
    history = []
    for step in range(args.steps):
        start = int(torch.randint(0, max_start + 1, (1,), generator=g).item())
        ids = train_ids[:, start : start + args.seq_len + 1].to("cuda")
        model.train()
        t = time.time()
        logits = model(
            input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False
        ).logits
        loss = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.shape[-1]).float(),
            ids[:, 1:].reshape(-1),
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        rec = {
            "step": step + 1,
            "train_loss": float(loss.item()),
            "grad_norm": float(gn.item()),
            "elapsed_s": time.time() - t,
        }
        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            rec["cal"] = evaluate(cal_ids)
            rec["val"] = evaluate(val_ids)
            print(
                f"step {step+1}/{args.steps} train={loss.item():.3f} "
                f"cal={rec['cal']['loss']:.3f} val={rec['val']['loss']:.3f} "
                f"cal_acc={rec['cal']['accuracy']:.3f} val_acc={rec['val']['accuracy']:.3f}",
                flush=True,
            )
        history.append(rec)
    after = {"cal": evaluate(cal_ids), "val": evaluate(val_ids)}
    print("AFTER", json.dumps(after), flush=True)
    adapter_state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if ("lora_A" in k) or ("lora_B" in k)
    }
    Path(args.save_adapters).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state": adapter_state,
            "targets": targets,
            "rank": args.rank,
            "alpha": args.alpha,
        },
        args.save_adapters,
    )
    print("saved adapters", len(adapter_state), "tensors", flush=True)

    # Free-generation and triad are done by a separate reload-aware script
    # (wrapper structure must be rebuilt before loading the adapter state).
    out = {
        "config": vars(args),
        "train_meta": meta,
        "before": before,
        "after": after,
        "history": history,
        "n_targets": len(targets),
        "adapter_params": int(sum(x.numel() for x in trainable)),
        "adapter_state": args.save_adapters,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
