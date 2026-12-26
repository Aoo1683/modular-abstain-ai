"""After a tool result, try prompt reconstructions with the tool-SFT adapter."""
from __future__ import annotations

import argparse
import json
import sys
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


def text_of(c):
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
    return str(c)


def convert(messages):
    out = []
    for m in messages:
        d = {"role": m["role"], "content": text_of(m.get("content"))}
        if m["role"] == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                fn = tc["function"]
                args = fn.get("arguments")
                if isinstance(args, str):
                    args = json.loads(args)
                tcs.append({"type": "function", "function": {"name": fn["name"], "arguments": args}})
            d["tool_calls"] = tcs
        out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", default="results/qwen4_core/top24_tool_lora40_v1_adapters.pt")
    ap.add_argument("--out", default="servers/posttool_prompt_results.json")
    args = ap.parse_args()
    base = ROOT / "models" / "ecore4b_qwen4core_top24"
    tok = AutoTokenizer.from_pretrained(str(base), trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(str(base))
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    model = Qwen4MoeForCausalLM.from_pretrained(str(base), config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda").eval()
    model.reset_kernels()
    add_lora(model, 8, 16.0)
    st = torch.load(args.adapters, map_location="cpu", weights_only=False)["state"]
    r = model.load_state_dict(st, strict=False)
    print("adapter unexpected", len(r.unexpected_keys), flush=True)
    j = json.loads((ROOT / "research/qwen4_core/data/hermes_success_request.json").read_text(encoding="utf-8"))
    tools = j["tools"]
    msgs = j["messages"][:4]
    system = msgs[0]["content"]
    user = text_of(msgs[1]["content"])
    result = text_of(msgs[3]["content"])
    convo = convert(msgs)
    no_call_sys = system + "\n\nThe web_search result is already in the conversation. Do not call any tool again; answer the user using that result."
    conditions = {
        "A_original_no_tools": (convo, None),
        "B_system_no_more_tools": ([{"role": "system", "content": no_call_sys}] + convo[1:], None),
        "C_fresh_user_with_result": ([
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": f"Question: {user}\n\nWeb search result:\n{result[:6000]}\n\nUse the result to answer the question. Do not call any tool."},
        ], None),
        "D_fresh_user_with_result_no_instr": ([
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": f"Question: {user}\n\nWeb search result:\n{result[:6000]}\n\nAnswer the question."},
        ], None),
        "E_original_with_tools": (convo, tools),
    }
    out = {}
    for name, (messages, t) in conditions.items():
        ids = tok.apply_chat_template(messages, tools=t, tokenize=True, add_generation_prompt=True, enable_thinking=False, reasoning_effort="off")
        inp = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            gen = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=128, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
        new = gen[0, inp.shape[1]:]
        try:
            parsed = encoding_qwen4.parse_assistant_response_ids(new.tolist(), tok)
        except Exception as e:
            parsed = {"parse_error": repr(e)}
        out[name] = {"prompt_ids": len(ids), "new_tokens": int(new.shape[0]), "parsed": parsed, "text": tok.decode(new, skip_special_tokens=True)[:1000]}
        print(name, "prompt", len(ids), "new", int(new.shape[0]), "calls", len(parsed.get("tool_calls") or []), "content", repr((parsed.get("content") or "")[:300]), flush=True)
        (ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
