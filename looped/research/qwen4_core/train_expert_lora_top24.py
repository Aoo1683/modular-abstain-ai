"""Train expert-fused-weight LoRA on the top-24 Qwen4 core (no distillation)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM
from transformers.utils import logging as hf_logging

from expert_lora_top24 import add_expert_lora

hf_logging.set_verbosity_error()
sys.path.insert(0, str(Path("research/qwen4_core").resolve()))
from calibrate_routers import build_calibration_ids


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
    p.add_argument("--train-data", default="research/qwen4_core/data/gsm8k_train200.json")
    p.add_argument("--out", default="results/qwen4_core/top24_expert_lora40.json")
    p.add_argument("--save-adapters", default="results/qwen4_core/top24_expert_lora40_adapters.pt")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    base = Path(r"C:\looped\models\ecore4b_qwen4core_top24")
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    train_rows = json.loads(Path(args.train_data).read_text(encoding="utf-8"))
    test_rows = json.loads(
        Path("research/qwen4_core/data/gsm8k_test60.json").read_text(encoding="utf-8")
    )
    train_ids, meta = build_calibration_ids(tok, train_rows, max_tokens=args.train_tokens)
    cal_ids, _ = build_calibration_ids(tok, test_rows[:2], max_tokens=256)
    val_ids, _ = build_calibration_ids(tok, test_rows[3:5], max_tokens=256)
    print("lengths", train_ids.shape, cal_ids.shape, val_ids.shape, flush=True)
    cfg = AutoConfig.from_pretrained(base)
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    t0 = time.time()
    model = Qwen4MoeForCausalLM.from_pretrained(
        base, config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda")
    model.reset_kernels()
    print("loaded", round(time.time() - t0, 1), "s", flush=True)
    targets = add_expert_lora(model, args.rank, args.alpha)
    for name, par in model.named_parameters():
        par.requires_grad_(
            (".gu_A" in name or ".gu_B" in name or ".down_A" in name or ".down_B" in name)
        )
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(
        "expert targets", len(targets), "trainable", sum(p.numel() for p in trainable),
        "alloc", round(torch.cuda.memory_allocated() / 1e9, 2), flush=True,
    )
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, foreach=False)
    g = torch.Generator().manual_seed(args.seed + 777)

    @torch.no_grad()
    def evaluate(ids):
        was = model.training
        model.eval()
        ids = ids.to("cuda")
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
        pp = logits[:, :-1, :]
        tgt = ids[:, 1:]
        loss = F.cross_entropy(pp.reshape(-1, pp.shape[-1]).float(), tgt.reshape(-1)).item()
        acc = (pp.argmax(-1) == tgt).float().mean().item()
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
        rec = {"step": step + 1, "train_loss": float(loss.item()), "grad_norm": float(gn.item()), "elapsed_s": time.time() - t}
        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            rec["cal"] = evaluate(cal_ids)
            rec["val"] = evaluate(val_ids)
            print(
                f"step {step+1}/{args.steps} train={loss.item():.3f} "
                f"cal={rec['cal']['loss']:.3f} val={rec['val']['loss']:.3f} "
                f"val_acc={rec['val']['accuracy']:.3f}", flush=True,
            )
        history.append(rec)
    after = {"cal": evaluate(cal_ids), "val": evaluate(val_ids)}
    print("AFTER", json.dumps(after), flush=True)
    state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if (".gu_A" in k or ".gu_B" in k or ".down_A" in k or ".down_B" in k)
    }
    Path(args.save_adapters).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state": state, "targets": targets, "rank": args.rank, "alpha": args.alpha, "kind": "expert_lora"},
        args.save_adapters,
    )
    out = {
        "config": vars(args),
        "before": before,
        "after": after,
        "history": history,
        "n_expert_modules": len(targets),
        "adapter_params": int(sum(p.numel() for p in trainable)),
        "adapter_state": args.save_adapters,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
