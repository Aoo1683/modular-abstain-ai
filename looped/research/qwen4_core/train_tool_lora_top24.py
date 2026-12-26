"""Synthetic native tool-call SFT for the top24 core (continuing LoRA40).

No teacher/distillation: gold examples are templated Qwen4 assistant messages
with a single web_search tool_call using the actual Hermes web tool schemas
captured from the successful Hermes request.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
ROOT = Path(r"C:\looped")
sys.path.insert(0, str(ROOT / "models" / "ecore4b_qwen4core_top24"))
sys.path.insert(0, str(ROOT / "research" / "qwen4_core"))
from train_lora_top24 import add_lora
import encoding_qwen4

QUERIES = [
    "who won the 2024 Nobel Prize in Literature",
    "capital of Australia",
    "population of Iceland",
    "current stable Python version",
    "chemical symbol for gold",
    "author of Hamlet",
    "boiling point of water in Celsius",
    "tallest mountain in Japan",
    "winner of the 2024 Ballon d'Or",
    "largest planet in the solar system",
    "currency of Switzerland",
    "current CEO of Microsoft",
    "2024 Nobel Prize in Physics",
    "best-selling book of 2024",
    "latest iPhone model",
    "weather in Seoul today",
    "score of the last Real Madrid match",
    "capital of Canada",
    "population of Tokyo",
    "how to convert 100 USD to EUR",
    "largest ocean on Earth",
    "inventor of the World Wide Web",
    "speed of light in meters per second",
    "first woman in space",
    "official language of Brazil",
    "largest desert in the world",
    "tallest building in the world",
    "winner of the 2024 FIFA Best Award",
    "how many moons does Mars have",
    "current time in New York",
    "who discovered penicillin",
    "when did World War II end",
    "national animal of Australia",
    "longest river in Africa",
    "capital of Mongolia",
    "current prime minister of the United Kingdom",
    "who wrote Pride and Prejudice",
    "how old is the universe",
    "latest news about SpaceX",
    "2024 Nobel Prize in Chemistry",
    "2024 Nobel Prize in Medicine",
    "2024 Nobel Peace Prize",
    "latest version of Windows 11",
    "weather in Paris",
    "president of France",
    "population of the United States 2024",
    "largest island in the world",
    "who painted the Mona Lisa",
    "year the Eiffel Tower was built",
    "how many countries are in the EU",
    "speed of sound in air",
    "latest stable Node.js version",
    "when is the next solar eclipse",
    "who won Eurovision 2024",
    "capital of Brazil",
    "population of India",
]
HOLDOUT = {
    "capital of Australia",
    "current stable Python version",
    "latest iPhone model",
    "winner of the 2024 Ballon d'Or",
}
TEMPLATES = [
    "Use the web_search tool to find {q}. Then report the answer.",
    "Search the web for {q} and tell me the answer.",
    "Please use web_search to check {q}.",
    "Look up {q} on the web.",
    "I need current information about {q}. Use web_search, then answer.",
    "Use the web_search tool with a concise query to find out: {q}.",
    "Can you find {q}? Use the web_search tool.",
    "Find the latest information on {q}.",
    "With web_search, look up {q}.",
    "Use web_search to find {q}.",
    "Can you tell me {q}?",
]
SYSTEM = "You are a helpful assistant. Use the provided tools when needed."


def build_examples(tok, tools, seed=0):
    rng = random.Random(seed)
    ex = []
    for q in QUERIES:
        if q in HOLDOUT:
            continue
        for t in rng.sample(TEMPLATES, k=4):
            user = t.format(q=q)
            msgs = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user},
            ]
            kw = dict(tools=tools, tokenize=True, enable_thinking=False, reasoning_effort="off")
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, **kw)
            gold = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": "web_search", "arguments": {"query": q}},
                    }
                ],
            }
            full = tok.apply_chat_template(msgs + [gold], add_generation_prompt=False, **kw)
            assert full[: len(prompt)] == prompt
            ex.append(
                {
                    "user": user,
                    "query": q,
                    "prompt_ids": prompt,
                    "answer_ids": full[len(prompt) :],
                }
            )
    # the exact successful Hermes user prompt should be in-distribution
    exact = "Use the web_search tool to find who won the 2024 Nobel Prize in Literature. Then report the answer."
    if not any(e["user"] == exact for e in ex):
        q = "who won the 2024 Nobel Prize in Literature"
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": exact}]
        kw = dict(tools=tools, tokenize=True, enable_thinking=False, reasoning_effort="off")
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, **kw)
        gold = {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "web_search", "arguments": {"query": q}}}]}
        full = tok.apply_chat_template(msgs + [gold], add_generation_prompt=False, **kw)
        ex.append({"user": exact, "query": q, "prompt_ids": prompt, "answer_ids": full[len(prompt):]})
    rng.shuffle(ex)
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-adapters", default=None)
    ap.add_argument("--out", default="results/qwen4_core/top24_tool_lora40_v1.json")
    ap.add_argument("--save-adapters", default="results/qwen4_core/top24_tool_lora40_v1_adapters.pt")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    base = ROOT / "models" / "ecore4b_qwen4core_top24"
    tok = AutoTokenizer.from_pretrained(str(base), trust_remote_code=True)
    req = json.loads((ROOT / "research/qwen4_core/data/hermes_success_request.json").read_text(encoding="utf-8"))
    tools = req["tools"]
    examples = build_examples(tok, tools)
    print("examples", len(examples), "avg prompt", round(sum(len(e["prompt_ids"]) for e in examples)/len(examples)), "avg ans", round(sum(len(e["answer_ids"]) for e in examples)/len(examples)), flush=True)
    (ROOT / "research/qwen4_core/data/synthetic_websearch_tool_examples.json").write_text(
        json.dumps([{k: v for k, v in e.items() if k in ("user", "query")} for e in examples], ensure_ascii=False, indent=1), encoding="utf-8")
    cfg = AutoConfig.from_pretrained(str(base))
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    model = Qwen4MoeForCausalLM.from_pretrained(str(base), config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda").eval()
    model.reset_kernels()
    targets = add_lora(model, args.rank, args.alpha)
    if args.init_adapters:
        st = torch.load(args.init_adapters, map_location="cpu", weights_only=False)["state"]
        rr = model.load_state_dict(st, strict=False)
        print("init adapter unexpected", len(rr.unexpected_keys), flush=True)
    for name, p in model.named_parameters():
        p.requires_grad_(("lora_A" in name) or ("lora_B" in name))
    trainable = [p for p in model.parameters() if p.requires_grad]
    print("trainable", sum(p.numel() for p in trainable), "targets", len(targets), flush=True)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, foreach=False)
    rng = random.Random(args.seed + 17)

    def make_batch(batch):
        maxlen = max(len(e["prompt_ids"]) + len(e["answer_ids"]) for e in batch)
        ids = torch.full((len(batch), maxlen), tok.eos_token_id, dtype=torch.long)
        attn = torch.zeros_like(ids)
        labels = torch.full((len(batch), maxlen), -100, dtype=torch.long)
        for i, e in enumerate(batch):
            p = e["prompt_ids"] + e["answer_ids"]
            ids[i, : len(p)] = torch.tensor(p)
            attn[i, : len(p)] = 1
            labels[i, len(e["prompt_ids"]) : len(p)] = torch.tensor(e["answer_ids"])
        return ids.cuda(), attn.cuda(), labels.cuda()

    @torch.no_grad()
    def quick_check(user, maxnew=128):
        was = model.training
        model.eval()
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        ids = tok.apply_chat_template(msgs, tools=tools, tokenize=True, add_generation_prompt=True, enable_thinking=False, reasoning_effort="off")
        inp = torch.tensor([ids], device="cuda")
        out = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=maxnew, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
        new = out[0, inp.shape[1] :]
        try:
            parsed = encoding_qwen4.parse_assistant_response_ids(new.tolist(), tok)
        except Exception as ex:
            parsed = {"parse_error": repr(ex)}
        if was:
            model.train()
        return parsed, tok.decode(new, skip_special_tokens=False)[:300]

    def check(ex):
        user = "Use the web_search tool to find the capital of Australia. Then report the answer."
        parsed, text = quick_check(user)
        return {"tool_calls": parsed.get("tool_calls") or [], "content": (parsed.get("content") or "")[:120], "text": text}

    def save_adapter():
        state = {k: v.detach().cpu() for k, v in model.state_dict().items() if ("lora_A" in k) or ("lora_B" in k)}
        Path(args.save_adapters).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": state, "targets": targets, "rank": args.rank, "alpha": args.alpha}, args.save_adapters)

    print("BEFORE", json.dumps(check(None), ensure_ascii=False)[:800], flush=True)
    hist = []
    t0 = time.time()
    for step in range(args.steps):
        batch = [examples[(step * args.batch + j) % len(examples)] for j in range(args.batch)]
        ids, attn, labels = make_batch(batch)
        model.train()
        t = time.time()
        logits = model(input_ids=ids, attention_mask=attn, use_cache=False).logits
        loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]).float(), labels[:, 1:].reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        rec = {"step": step + 1, "loss": round(float(loss.item()), 3), "gn": round(float(gn.item()), 2), "sec": round(time.time() - t, 1)}
        hist.append(rec)
        if (step + 1) % 10 == 0 or step == args.steps - 1:
            c = check(None)
            rec["tool_calls"] = len(c["tool_calls"])
            print("STEP", rec, "CHECK", len(c["tool_calls"]), c["content"], flush=True)
            if c["tool_calls"]:
                save_adapter()
                print("saved checkpoint", args.save_adapters, "at step", step + 1, flush=True)
            (ROOT / args.out).write_text(json.dumps({"config": vars(args), "history": hist, "last_check": c}, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            print("STEP", rec, flush=True)
    final = check(None)
    # actual Hermes first-turn prompt (long system, web tools)
    msgs = req["messages"][:2]
    ids = tok.apply_chat_template(msgs, tools=tools, tokenize=True, add_generation_prompt=True, enable_thinking=False, reasoning_effort="off")
    inp = torch.tensor([ids], device="cuda")
    model.eval()
    with torch.no_grad():
        out = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=128, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
    new = out[0, inp.shape[1] :]
    try:
        hp = encoding_qwen4.parse_assistant_response_ids(new.tolist(), tok)
    except Exception as e:
        hp = {"parse_error": repr(e)}
    print("HERMES_PROMPT_CHECK", json.dumps({"prompt": int(inp.shape[1]), "new": int(new.shape[0]), "parsed": hp}, ensure_ascii=False)[:1500], flush=True)
    save_adapter()
    print("saved", args.save_adapters, "seconds", round(time.time() - t0, 1), flush=True)
    (ROOT / args.out).write_text(json.dumps({"config": vars(args), "history": hist, "last_check": final, "hermes_prompt_check": hp}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
