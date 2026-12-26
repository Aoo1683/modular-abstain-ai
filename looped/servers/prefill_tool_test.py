"""Constrained tool-call prefill test on top24 (base or LoRA40)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM
from transformers.utils import logging as hf_logging

ROOT = Path(r"C:\looped")
hf_logging.set_verbosity_error()
sys.path.insert(0, str(ROOT / "models" / "ecore4b_qwen4core_top24"))
sys.path.insert(0, str(ROOT / "research" / "qwen4_core"))
from tool_variant_test import WEB_TOOL
from train_lora_top24 import add_lora
import encoding_qwen4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", default=None)
    ap.add_argument("--label", default="base")
    ap.add_argument("--out", default="servers/prefill_tool_results.json")
    args = ap.parse_args()
    base = ROOT / "models" / "ecore4b_qwen4core_top24"
    tok = AutoTokenizer.from_pretrained(str(base), trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(str(base))
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    model = Qwen4MoeForCausalLM.from_pretrained(
        str(base), config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda").eval()
    model.reset_kernels()
    if args.adapters:
        add_lora(model, 8, 16.0)
        st = torch.load(args.adapters, map_location="cpu", weights_only=False)["state"]
        r = model.load_state_dict(st, strict=False)
        print("adapter loaded", "unexpected", len(r.unexpected_keys), flush=True)
    query = "Use the web_search tool to find who won the 2024 Nobel Prize in Literature. Then report the answer."
    msgs = [{"role": "user", "content": query}]
    ids = tok.apply_chat_template(
        msgs,
        tools=[WEB_TOOL],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        reasoning_effort="off",
    )
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    print("prompt", len(ids), flush=True)
    prompt = torch.tensor([ids], device="cuda")
    # diagnostic: probability of <tool_call> as first continuation token
    with torch.no_grad():
        logits = model(input_ids=prompt, attention_mask=torch.ones_like(prompt), logits_to_keep=1, use_cache=False).logits[0, -1].float()
        tc_id = tok.convert_tokens_to_ids("<tool_call>")
        p_tc = float(torch.softmax(logits, -1)[tc_id])
        top = torch.topk(logits, 8).indices.tolist()
        print("DIAG p_tool_call", round(p_tc, 5), "top", [(tok.decode([i]), round(float(logits[i]), 2)) for i in top], flush=True)
    prefixes = {
        "open_only": "<tool_call>\n",
        "function_fixed": "<tool_call>\n<function=web_search>\n",
        "query_field": "<tool_call>\n<function=web_search>\n<parameter=query>\n",
    }
    out = {}
    for name, prefix in prefixes.items():
        pids = tok.encode(prefix, add_special_tokens=False)
        full = torch.cat([prompt, torch.tensor([pids], device="cuda")], dim=1)
        t = time.time()
        with torch.no_grad():
            gen = model.generate(
                input_ids=full,
                attention_mask=torch.ones_like(full),
                max_new_tokens=96 if name == "query_field" else 220,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.eos_token_id,
                eos_token_id=tok.eos_token_id,
            )
        new = gen[0, full.shape[1] :]
        text = tok.decode(new, skip_special_tokens=False)
        fulltext = prefix + text
        # if query_field prefix: close the markup and try official parser
        if name == "query_field":
            # generated may stop at EOS before close; inspect raw text and parse after closing
            closed = fulltext + "\n</parameter>\n</function>\n</tool_call>"
            try:
                parsed = encoding_qwen4.parse_assistant_response_ids(
                    tok.encode(closed, add_special_tokens=False), tok
                )
            except Exception as e:
                parsed = {"parse_error": repr(e), "closed_text": closed[:500]}
        else:
            try:
                parsed = encoding_qwen4.parse_assistant_response_ids(
                    tok.encode(fulltext, add_special_tokens=False), tok
                )
            except Exception as e:
                parsed = {"parse_error": repr(e)}
        out[name] = {
            "prompt": len(ids),
            "new_tokens": int(new.shape[0]),
            "seconds": round(time.time() - t, 1),
            "raw_continuation": text[:1200],
            "parsed": parsed,
        }
        print(name, "new", int(new.shape[0]), "sec", round(time.time() - t, 1), "raw", repr(text[:500]), flush=True)
        Path(args.out).write_text(json.dumps({args.label: out}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
