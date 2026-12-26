"""Continue top-24 LoRA training on fresh synthetic arithmetic multiple-choice
items using answer-letter next-token loss.  Items are generated with seeds
1..10 (200 items) and filtered against the evaluation prompt set so no
evaluation item is used for training.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM
from transformers.utils import logging as hf_logging

from train_lora_top24 import add_lora

hf_logging.set_verbosity_error()
sys.path.insert(0, str(Path("research/qwen4_core").resolve()))
sys.path.insert(0, str(Path("research/minimal_core").resolve()))
from build_probe_triad import make_reasoning


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--seq-len", type=int, default=112)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--init-adapters", default="results/qwen4_core/top24_lora40_adapters.pt")
    p.add_argument("--out", default="results/qwen4_core/top24_mathmc30.json")
    p.add_argument("--save-adapters", default="results/qwen4_core/top24_mathmc30_adapters.pt")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    base = Path(r"C:\looped\models\ecore4b_qwen4core_top24")
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    eval_items = json.loads(
        Path("research/minimal_core/data/probe_triad.json").read_text(encoding="utf-8")
    )["items"]
    eval_prompts = {x["prompt"] for x in eval_items if x["category"] == "reasoning"}
    items = []
    for seed in range(1, 11):
        for x in make_reasoning(random.Random(seed)):
            if x["prompt"] not in eval_prompts:
                items.append(x)
    # Deduplicate identical generated prompts (possible for small numbers).
    seen = set()
    unique_items = []
    for x in items:
        if x["prompt"] not in seen:
            seen.add(x["prompt"])
            unique_items.append(x)
    items = unique_items
    print("training items", len(items), "eval items", len(eval_prompts), flush=True)
    seqs = []
    letters = {L: tok.encode(L, add_special_tokens=False)[0] for L in "ABCD"}
    for x in items:
        chat = tok.apply_chat_template(
            [{"role": "user", "content": x["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if isinstance(chat, dict):
            chat = chat["input_ids"]
        seq = list(chat) + [letters[x["answer"]]]
        if len(seq) > args.seq_len:
            seq = seq[-args.seq_len :]
        seqs.append(torch.tensor(seq, dtype=torch.long))
    lengths = [len(s) for s in seqs]
    print("seq length min/median/max", min(lengths), sorted(lengths)[len(lengths)//2], max(lengths), flush=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    pad_to = args.seq_len

    cfg = AutoConfig.from_pretrained(base)
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    t0 = time.time()
    model = Qwen4MoeForCausalLM.from_pretrained(
        base, config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda")
    model.reset_kernels()
    targets = add_lora(model, 8, 16.0)
    saved = torch.load(args.init_adapters, map_location="cpu", weights_only=False)
    res = model.load_state_dict(saved["state"], strict=False)
    print(
        "init adapter loaded; unexpected", len(res.unexpected_keys),
        "loaded", round(time.time() - t0, 1), "s", flush=True,
    )
    for name, par in model.named_parameters():
        par.requires_grad_(("lora_A" in name) or ("lora_B" in name))
    trainable = [par for par in model.parameters() if par.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, foreach=False)
    g = torch.Generator().manual_seed(args.seed)

    def batch_for(idx: int):
        seq = seqs[idx]
        pad_n = pad_to - len(seq)
        ids = torch.cat([torch.full((pad_n,), pad_id, dtype=torch.long), seq])
        mask = torch.cat([torch.zeros(pad_n, dtype=torch.long), torch.ones(len(seq), dtype=torch.long)])
        return ids.unsqueeze(0).to("cuda"), mask.unsqueeze(0).to("cuda")

    history = []
    for step in range(args.steps):
        idx = int(torch.randint(0, len(seqs), (1,), generator=g).item())
        x = items[idx]
        letter_id = letters[x["answer"]]
        ids, mask = batch_for(idx)
        model.train()
        t = time.time()
        out = model(
            input_ids=ids, attention_mask=mask, logits_to_keep=1, use_cache=False
        )
        logits = out.logits[:, -1, :]  # [1, vocab]
        loss = F.cross_entropy(logits.float(), torch.tensor([letter_id], device="cuda"))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        pred = int(logits.argmax(-1).item())
        rec = {
            "step": step + 1,
            "item": idx,
            "template": x["template"],
            "answer": x["answer"],
            "pred": "ABCD"[(pred - 32)] if 32 <= pred <= 35 else str(pred),
            "loss": float(loss.item()),
            "grad_norm": float(gn.item()),
            "elapsed_s": time.time() - t,
            "correct": pred == letter_id,
        }
        history.append(rec)
        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            recent = history[-min(args.eval_every, len(history)):]
            print(
                f"step {step+1}/{args.steps} loss {loss.item():.3f} "
                f"recent_acc {sum(r['correct'] for r in recent)/len(recent):.2f} "
                f"elapsed {time.time()-t:.1f}s",
                flush=True,
            )
    adapter_state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if ("lora_A" in k) or ("lora_B" in k)
    }
    torch.save(
        {"state": adapter_state, "targets": targets, "rank": 8, "alpha": 16.0},
        args.save_adapters,
    )
    out = {
        "config": vars(args),
        "training_items": len(seqs),
        "history": history,
        "recent_accuracy": sum(r["correct"] for r in history) / len(history),
        "adapter_state": args.save_adapters,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
