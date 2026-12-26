"""Router-only next-token calibration of the top-24 Qwen4 core.

Only the gate weights and shared-expert gates are trainable (2.048M params).
No teacher logits, no generated distillation data: just standard causal LM
cross-entropy on tokenized GSM8K train rationales.
"""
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

hf_logging.set_verbosity_error()
sys.path.insert(0, str(Path("research/qwen4_core").resolve()))
from calibrate_routers import build_calibration_ids


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--train-tokens", type=int, default=8192)
    p.add_argument("--out", default="results/qwen4_core/router_ft30.json")
    p.add_argument("--save-router", default="results/qwen4_core/router_ft30_state.pt")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    target = Path(r"C:\looped\models\ecore4b_qwen4core_top24")
    tokenizer = AutoTokenizer.from_pretrained(target, trust_remote_code=True)
    train_rows = json.loads(
        Path("research/qwen4_core/data/gsm8k_train200.json").read_text(encoding="utf-8")
    )
    test_rows = json.loads(
        Path("research/qwen4_core/data/gsm8k_test60.json").read_text(encoding="utf-8")
    )
    train_ids, _ = build_calibration_ids(
        tokenizer, train_rows, max_tokens=args.train_tokens
    )
    cal_ids, _ = build_calibration_ids(tokenizer, test_rows[:2], max_tokens=256)
    val_ids, _ = build_calibration_ids(tokenizer, test_rows[3:5], max_tokens=256)
    print("token lengths", train_ids.shape, cal_ids.shape, val_ids.shape, flush=True)

    cfg = AutoConfig.from_pretrained(target)
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    t0 = time.time()
    model = Qwen4MoeForCausalLM.from_pretrained(
        target, config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda")
    model.reset_kernels()
    print("loaded", round(time.time() - t0, 1), "s", flush=True)
    for name, par in model.named_parameters():
        par.requires_grad_(("mlp.gate.weight" in name) or ("mlp.shared_expert_gate.weight" in name))
    trainable = [par for par in model.parameters() if par.requires_grad]
    print("trainable", sum(x.numel() for x in trainable), flush=True)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, foreach=False)
    g = torch.Generator().manual_seed(args.seed + 123)

    @torch.no_grad()
    def evaluate(ids: torch.Tensor) -> dict:
        was_training = model.training
        model.eval()
        ids = ids.to("cuda")
        logits = model(
            input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False
        ).logits
        p = logits[:, :-1, :]
        tgt = ids[:, 1:]
        loss = F.cross_entropy(
            p.reshape(-1, p.shape[-1]).float(), tgt.reshape(-1)
        ).item()
        acc = (p.argmax(-1) == tgt).float().mean().item()
        if was_training:
            model.train()
        return {"loss": loss, "perplexity": math.exp(loss), "accuracy": acc}

    history = []
    before = {"cal": evaluate(cal_ids), "val": evaluate(val_ids)}
    print("BEFORE", json.dumps(before), flush=True)
    max_start = train_ids.shape[1] - args.seq_len - 1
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
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        rec = {
            "step": step + 1,
            "train_loss": float(loss.item()),
            "grad_norm": float(grad_norm.item()),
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

    # Save only the router calibration state, not another full model copy.
    router_state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if ("mlp.gate.weight" in k) or ("mlp.shared_expert_gate.weight" in k)
    }
    Path(args.save_router).parent.mkdir(parents=True, exist_ok=True)
    torch.save(router_state, args.save_router)

    # Free generation check with the calibrated routers.
    model.eval()
    gens = []
    for prompt in [
        "What is 17*19? Answer briefly.",
        "Write one short sentence about the sea.",
    ]:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            out = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=48,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True)
        gens.append({"prompt": prompt, "text": text})
        print("GEN", text[:400], flush=True)
    result = {
        "config": vars(args),
        "before": before,
        "after": after,
        "history": history,
        "generations": gens,
        "router_state": args.save_router,
    }
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
