"""Test tool-call behaviour of top24 base / LoRA40 under prompt variants."""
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
from train_lora_top24 import add_lora
import encoding_qwen4

WEB_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for current information and return search results.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Search query"}},
            "required": ["query"],
        },
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", default=None)
    ap.add_argument("--label", default="base")
    ap.add_argument("--out", default="servers/tool_variant_results.json")
    args = ap.parse_args()
    base = ROOT / "models" / "ecore4b_qwen4core_top24"
    tok = AutoTokenizer.from_pretrained(str(base), trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(str(base))
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    t0 = time.time()
    model = Qwen4MoeForCausalLM.from_pretrained(
        str(base), config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda").eval()
    model.reset_kernels()
    if args.adapters:
        add_lora(model, 8, 16.0)
        state = torch.load(args.adapters, map_location="cpu", weights_only=False)["state"]
        r = model.load_state_dict(state, strict=False)
        print("adapter loaded; unexpected", len(r.unexpected_keys), flush=True)
    print("loaded", round(time.time() - t0, 1), "s", flush=True)

    query = "Use the web_search tool to find who won the 2024 Nobel Prize in Literature. Then report the answer."
    base_messages = [{"role": "user", "content": query}]
    fewshot = [
        {"role": "user", "content": "Find the capital of France."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "arguments": {"query": "capital of France"},
                    },
                }
            ],
        },
        {"role": "tool", "content": "Paris is the capital of France."},
        {"role": "assistant", "content": "Paris is the capital of France."},
        {"role": "user", "content": query},
    ]
    short_system = [
        {"role": "system", "content": "You are a helpful assistant. Use the provided tools when needed."},
        {"role": "user", "content": query},
    ]
    conditions = [
        ("plain_off", base_messages, False, "off", 320),
        ("plain_thinking_high", base_messages, True, "high", 512),
        ("short_system_off", short_system, False, "off", 320),
        ("fewshot_off", fewshot, False, "off", 320),
    ]
    out = {}
    for name, msgs, thinking, effort, maxnew in conditions:
        ids = tok.apply_chat_template(
            msgs,
            tools=[WEB_TOOL],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=thinking,
            reasoning_effort=effort,
        )
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        inp = torch.tensor([ids], device="cuda")
        t = time.time()
        with torch.no_grad():
            gen = model.generate(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=maxnew,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.eos_token_id,
                eos_token_id=tok.eos_token_id,
            )
        new = gen[0, inp.shape[1] :]
        try:
            parsed = encoding_qwen4.parse_assistant_response_ids(new.tolist(), tok)
        except Exception as e:
            parsed = {"parse_error": repr(e)}
        text = tok.decode(new, skip_special_tokens=False)
        rec = {
            "prompt_ids": int(inp.shape[1]),
            "new_tokens": int(new.shape[0]),
            "seconds": round(time.time() - t, 1),
            "parsed": parsed,
            "text": text[:1500],
        }
        out[name] = rec
        print(
            name,
            "prompt",
            rec["prompt_ids"],
            "new",
            rec["new_tokens"],
            "sec",
            rec["seconds"],
            "tool_calls",
            len(parsed.get("tool_calls") or []),
            "content",
            repr((parsed.get("content") or "")[:200]),
            flush=True,
        )
        Path(args.out).write_text(
            json.dumps({args.label: out}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
