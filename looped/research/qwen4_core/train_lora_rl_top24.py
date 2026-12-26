"""Verifier-based REINFORCE recovery on top-24 with fresh synthetic arithmetic MC.

No teacher logits.  Reward = 1 iff sampled option letter equals the known
arithmetic answer (verifiable reward).  Uses a 4-sample REINFORCE estimate per
prompt and an EMA baseline.  Linear LoRA adapters (602 modules, rank 8).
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
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--seq-len", type=int, default=112)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--out", default="results/qwen4_core/top24_rl40.json")
    p.add_argument("--save-adapters", default="results/qwen4_core/top24_rl40_adapters.pt")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    base = Path(r"C:\looped\models\ecore4b_qwen4core_top24")
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    eval_prompts = {
        x["prompt"]
        for x in json.load(
            open("research/minimal_core/data/probe_triad.json", encoding="utf-8")
        )["items"]
        if x["category"] == "reasoning"
    }
    items = []
    for seed in range(1, 11):
        for x in make_reasoning(random.Random(seed)):
            if x["prompt"] not in eval_prompts:
                items.append(x)
    # dedupe
    seen = set()
    items = [x for x in items if not (x["prompt"] in seen or seen.add(x["prompt"]))]
    print("train items", len(items), flush=True)
    letters = {L: tok.encode(L, add_special_tokens=False)[0] for L in "ABCD"}
    seqs = []
    for x in items:
        chat = tok.apply_chat_template(
            [{"role": "user", "content": x["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if isinstance(chat, dict):
            chat = chat["input_ids"]
        seq = torch.tensor(chat, dtype=torch.long)
        if len(seq) > args.seq_len:
            seq = seq[-args.seq_len :]
        seqs.append(seq)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    cfg = AutoConfig.from_pretrained(base)
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    t0 = time.time()
    model = Qwen4MoeForCausalLM.from_pretrained(
        base, config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda")
    model.reset_kernels()
    targets = add_lora(model, 8, 16.0)
    for n, par in model.named_parameters():
        par.requires_grad_(("lora_A" in n) or ("lora_B" in n))
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, foreach=False)
    print("loaded+LoRA", round(time.time() - t0, 1), "s trainable", sum(p.numel() for p in trainable), flush=True)
    g = torch.Generator().manual_seed(args.seed)
    baseline = 0.25
    history = []

    def padded(idx):
        seq = seqs[idx]
        pad_n = args.seq_len - len(seq)
        ids = torch.cat([torch.full((pad_n,), pad_id, dtype=torch.long), seq])
        mask = torch.cat([torch.zeros(pad_n, dtype=torch.long), torch.ones(len(seq), dtype=torch.long)])
        return ids.unsqueeze(0).cuda(), mask.unsqueeze(0).cuda()

    for step in range(args.steps):
        idx = int(torch.randint(0, len(seqs), (1,), generator=g).item())
        x = items[idx]
        corr = ord(x["answer"]) - 65
        ids, mask = padded(idx)
        model.train()
        t = time.time()
        logits = model(
            input_ids=ids, attention_mask=mask, logits_to_keep=1, use_cache=False
        ).logits[:, -1, :].float()
        opt_ids = [letters[L] for L in "ABCD"[: len(x["options"])]]
        op = logits[0, opt_ids]
        probs = torch.softmax(op, -1)
        dist = torch.distributions.Categorical(probs=probs)
        acts = dist.sample((args.samples,))  # [K]
        logp = torch.log_softmax(op, -1)[acts]
        rewards = (acts == corr).float()
        adv = rewards - baseline
        entropy = -(probs * torch.log(probs + 1e-12)).sum()
        loss = -(adv * logp).mean() - args.entropy * entropy
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        baseline = 0.95 * baseline + 0.05 * float(rewards.mean().item())
        rec = {
            "step": step + 1,
            "item": idx,
            "loss": float(loss.item()),
            "mean_reward": float(rewards.mean().item()),
            "probs_correct": float(probs[corr].item()),
            "grad_norm": float(gn.item()),
            "elapsed_s": time.time() - t,
        }
        history.append(rec)
        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            rr = history[-args.eval_every :]
            print(
                f"step {step+1}/{args.steps} mean_reward {sum(r['mean_reward'] for r in rr)/len(rr):.2f} "
                f"p_correct {sum(r['probs_correct'] for r in rr)/len(rr):.3f}",
                flush=True,
            )
    state = {k: v.detach().cpu() for k, v in model.state_dict().items() if ("lora_A" in k or "lora_B" in k)}
    torch.save({"state": state, "targets": targets, "rank": 8, "alpha": 16.0, "kind": "rl_reinforce"}, args.save_adapters)
    out = {"config": vars(args), "history": history, "adapter_state": args.save_adapters}
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
