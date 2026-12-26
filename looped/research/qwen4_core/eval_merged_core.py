"""Evaluate a merged Qwen4 top-24 core: teacher-forced loss, triad, generation."""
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
sys.path.insert(0, str(Path("research/minimal_core").resolve()))
from calibrate_routers import build_calibration_ids
from eval_triad import score_items, summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=r"C:\looped\models\ecore4b_qwen4core_top24_reamavg")
    p.add_argument("--base-tokenizer", default=r"C:\looped\models\ecore4b_qwen4core_top24")
    p.add_argument("--out", default="results/qwen4_core/merged_eval.json")
    p.add_argument(
        "--router-state", default=None, help="optional router-only SFT state"
    )
    args = p.parse_args()
    model_path = Path(args.model)
    tok = AutoTokenizer.from_pretrained(args.base_tokenizer, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(model_path)
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    print("loading", model_path, flush=True)
    t0 = time.time()
    model = Qwen4MoeForCausalLM.from_pretrained(
        model_path, config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda").eval()
    model.reset_kernels()
    print("loaded", round(time.time() - t0, 1), "s", flush=True)
    if args.router_state:
        state = torch.load(args.router_state, map_location="cpu", weights_only=False)
        res = model.load_state_dict(state, strict=False)
        print("router state unexpected", len(res.unexpected_keys), flush=True)

    rows = json.loads(
        Path("research/qwen4_core/data/gsm8k_test60.json").read_text(encoding="utf-8")
    )
    cal_ids, _ = build_calibration_ids(tok, rows[:2], max_tokens=256)
    val_ids, _ = build_calibration_ids(tok, rows[3:5], max_tokens=256)
    tf = {}
    for name, ids in [("cal", cal_ids), ("val", val_ids)]:
        ids = ids.to("cuda")
        with torch.no_grad():
            logits = model(
                input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False
            ).logits
        p_ = logits[:, :-1, :]
        tgt = ids[:, 1:]
        loss = F.cross_entropy(
            p_.reshape(-1, p_.shape[-1]).float(), tgt.reshape(-1)
        ).item()
        acc = (p_.argmax(-1) == tgt).float().mean().item()
        tf[name] = {"loss": loss, "perplexity": math.exp(loss), "accuracy": acc}
        print("TF", name, tf[name], flush=True)
        del logits, p_
        torch.cuda.empty_cache()

    items = json.loads(
        Path("research/minimal_core/data/probe_triad.json").read_text(encoding="utf-8")
    )["items"]
    tt = time.time()
    results = score_items(model, tok, items, batch_size=2)
    triad = summarize(results)
    print("TRIAD", triad, "time", round(time.time() - tt, 1), flush=True)

    # One short free-generation check, same as earlier top24 evaluation.
    chat = tok.apply_chat_template(
        [{"role": "user", "content": "What is 17*19? Answer briefly."}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = torch.tensor([chat], device="cuda")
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
    print("GEN", repr(text[:400]), flush=True)
    out_obj = {
        "model": str(model_path),
        "router_state": args.router_state,
        "teacher_forced": tf,
        "triad": triad,
        "triad_results": results,
        "generation": text,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
