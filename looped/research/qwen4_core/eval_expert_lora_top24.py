"""Reload an expert-fused-weight LoRA state and evaluate loss/triad/generation."""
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
sys.path.insert(0, str(Path("research/minimal_core").resolve()))
from calibrate_routers import build_calibration_ids
from eval_triad import score_items, summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapters", required=True)
    p.add_argument("--out", default="results/qwen4_core/top24_expert_lora_eval.json")
    p.add_argument("--batch-size", type=int, default=2)
    args = p.parse_args()
    saved = torch.load(args.adapters, map_location="cpu", weights_only=False)
    rank, alpha = int(saved["rank"]), float(saved["alpha"])
    base = Path(r"C:\looped\models\ecore4b_qwen4core_top24")
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(base)
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    model = Qwen4MoeForCausalLM.from_pretrained(
        base, config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda").eval()
    model.reset_kernels()
    targets = add_expert_lora(model, rank, alpha)
    res = model.load_state_dict(saved["state"], strict=False)
    print("adapter load unexpected", len(res.unexpected_keys), "missing", len(res.missing_keys), flush=True)
    model.eval()
    rows = json.loads(
        Path("research/qwen4_core/data/gsm8k_test60.json").read_text(encoding="utf-8")
    )
    cal_ids, _ = build_calibration_ids(tok, rows[:2], max_tokens=256)
    val_ids, _ = build_calibration_ids(tok, rows[3:5], max_tokens=256)
    tf = {}
    for name, ids in [("cal", cal_ids), ("val", val_ids)]:
        ids = ids.to("cuda")
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
        pp = logits[:, :-1, :]
        tgt = ids[:, 1:]
        loss = F.cross_entropy(pp.reshape(-1, pp.shape[-1]).float(), tgt.reshape(-1)).item()
        acc = (pp.argmax(-1) == tgt).float().mean().item()
        tf[name] = {"loss": loss, "perplexity": math.exp(loss), "accuracy": acc}
        print("TF", name, tf[name], flush=True)
    items = json.loads(
        Path("research/minimal_core/data/probe_triad.json").read_text(encoding="utf-8")
    )["items"]
    tt = time.time()
    results = score_items(model, tok, items, args.batch_size)
    triad = summarize(results)
    print("TRIAD", triad, "time", round(time.time() - tt, 1), flush=True)
    gens = []
    for prompt in [
        "What is 17*19? Answer briefly.",
        "Write one short sentence about the sea.",
    ]:
        ids = tok.apply_chat_template(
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
                pad_token_id=tok.eos_token_id,
                eos_token_id=tok.eos_token_id,
            )
        text = tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True)
        gens.append({"prompt": prompt, "text": text})
        print("GEN", repr(text[:400]), flush=True)
    out_obj = {
        "adapters": args.adapters,
        "kind": "expert_lora",
        "rank": rank,
        "alpha": alpha,
        "teacher_forced": tf,
        "triad": triad,
        "triad_results": results,
        "generations": gens,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
