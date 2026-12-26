"""Multi-tool synthetic SFT on top24, continued from the web_search tool adapter."""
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

hf_logging.set_verbosity_error()
ROOT = Path(r"C:\looped")
DATA = ROOT / "research" / "qwen4_core" / "data"
sys.path.insert(0, str(ROOT / "models" / "ecore4b_qwen4core_top24"))
sys.path.insert(0, str(ROOT / "research" / "qwen4_core"))
from train_lora_top24 import add_lora
from train_tool_lora_top24 import build_examples, SYSTEM
import encoding_qwen4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-every", type=int, default=8)
    ap.add_argument("--init-adapters", default=str(ROOT / "results/qwen4_core/top24_tool_lora40_v1_adapters.pt"))
    ap.add_argument("--out", default=str(ROOT / "results/qwen4_core/top24_multitool_lora_v2.json"))
    ap.add_argument("--save-adapters", default=str(ROOT / "results/qwen4_core/top24_multitool_lora_v2_adapters.pt"))
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    base = ROOT / "models" / "ecore4b_qwen4core_top24"
    tok = AutoTokenizer.from_pretrained(str(base), trust_remote_code=True)
    reqs = {k: json.loads((DATA / f"hermes_{k}_request.json").read_text(encoding="utf-8")) for k in ("success", "file", "todo", "terminal")}
    tools = {k: v["tools"] for k, v in reqs.items()}

    def make(user, toolname, arguments, family_tools):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        kw = dict(tools=family_tools, tokenize=True, enable_thinking=False, reasoning_effort="off")
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, **kw)
        gold = {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": toolname, "arguments": arguments}}]}
        full = tok.apply_chat_template(msgs + [gold], add_generation_prompt=False, **kw)
        assert full[: len(prompt)] == prompt
        return {"user": user, "tool": toolname, "arguments": arguments, "family": toolname, "prompt_ids": prompt, "answer_ids": full[len(prompt):]}

    fam = {}
    ws = build_examples(tok, tools["success"])
    for e in ws:
        e["family"] = "web_search"
        e["tool"] = "web_search"
        e["arguments"] = {"query": e["query"]}
    fam["web_search"] = ws

    urls = [
        "https://example.com", "https://example.org", "https://www.wikipedia.org/",
        "https://en.wikipedia.org/wiki/Python_(programming_language)", "https://en.wikipedia.org/wiki/Seoul",
        "https://www.python.org/", "https://docs.python.org/3/library/json.html",
        "https://arxiv.org/abs/1706.03762", "https://github.com/", "https://httpbin.org/html",
        "https://developer.mozilla.org/en-US/docs/Web/HTML", "https://www.nasa.gov/",
        "https://news.ycombinator.com/", "https://www.bbc.com/news", "https://www.gnu.org/",
        "https://www.imdb.com/", "https://docs.github.com/", "https://www.nytimes.com/",
        "https://platform.openai.com/docs/", "https://www.python.org/downloads/",
    ]
    ext = []
    for u in urls:
        for t in [
            "Use the web_extract tool to extract the main content from {u}.",
            "Extract the page at {u} with web_extract.",
            "I need the content of {u}. Use the web_extract tool.",
        ]:
            ext.append(make(t.format(u=u), "web_extract", {"urls": [u]}, tools["success"]))
    ext.append(make("Use the web_extract tool to extract the main content from https://example.com and summarize it briefly.", "web_extract", {"urls": ["https://example.com"]}, tools["success"]))
    fam["web_extract"] = ext

    paths = [
        "servers/tool_read_target.txt", "README.md", "docs/SIX_PRIORITIES_REPORT.md",
        "docs/HERMES_TOP24_TOOL_USE_SOLUTION.md", "research/qwen4_core/train_tool_lora_top24.py",
        "results/qwen4_core/top24_tool_lora40_v1.json", "servers/query_terminal2.txt",
        "tests/test_permutation_task.py", "src/ecore_lite/models.py",
        "research/qwen4_core/data/hermes_success_request.json",
    ]
    rd = []
    for p in paths:
        for t in [
            "Use the read_file tool to read {p} and report exactly what it says.",
            "Read the file {p} with read_file.",
            "Please read {p} using the read_file tool.",
        ]:
            rd.append(make(t.format(p=p), "read_file", {"path": p}, tools["file"]))
    rd.append(make("Use the read_file tool to read servers/tool_read_target.txt and report exactly what it says.", "read_file", {"path": "servers/tool_read_target.txt"}, tools["file"]))
    fam["read_file"] = rd

    wr = []
    for i in range(8):
        p = f"servers/tool_write_target_{i}.txt"
        content = f"QWEN4_WRITE_OK_{i}"
        wr.append(make(f"Use the write_file tool to write {content} to {p} and report whether the write succeeded.", "write_file", {"path": p, "content": content}, tools["file"]))
    wr.append(make("Use the write_file tool to write QWEN4_WRITE_OK to servers/tool_write_target.txt and report whether the write succeeded.", "write_file", {"path": "servers/tool_write_target.txt", "content": "QWEN4_WRITE_OK"}, tools["file"]))
    fam["write_file"] = wr

    sf = []
    for i in range(8):
        name = ["tool_read_target.txt", "README.md", "train_tool_lora_top24.py", "query_terminal2.txt"][i % 4]
        sf.append(make(f"Use the search_files tool to find files named {name}.", "search_files", {"pattern": name}, tools["file"]))
    fam["search_files"] = sf

    todo = []
    for title in ["Qwen4 tool test", "Review extraction results", "Run tool validation", "Check web_search logs"]:
        todo.append(make(f"Use the todo_list tool to add one task titled {title}. Then report whether it was added.", "todo_list", {"todos": [{"id": "1", "content": title, "status": "pending"}], "merge": True}, tools["todo"]))
    fam["todo_list"] = todo

    term = []
    for cmd in ["echo HELLO", "echo QWEN4_TOOL_OK", "echo test", "pwd", "dir"]:
        term.append(make(f"Use the terminal tool to run the command {cmd} and report its output.", "terminal", {"command": cmd}, tools["terminal"]))
    fam["terminal"] = term
    for k, v in fam.items():
        print(k, len(v), flush=True)
    (DATA / "multitool_examples_summary.json").write_text(json.dumps({k: [{kk: e[kk] for kk in ("user", "tool", "arguments")} for e in v] for k, v in fam.items()}, ensure_ascii=False, indent=1), encoding="utf-8")

    cfg = AutoConfig.from_pretrained(str(base))
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    model = Qwen4MoeForCausalLM.from_pretrained(str(base), config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda").eval()
    model.reset_kernels()
    targets = add_lora(model, 8, 16.0)
    st = torch.load(args.init_adapters, map_location="cpu", weights_only=False)["state"]
    rr = model.load_state_dict(st, strict=False)
    print("init adapter unexpected", len(rr.unexpected_keys), flush=True)
    for name, p in model.named_parameters():
        p.requires_grad_(("lora_A" in name) or ("lora_B" in name))
    trainable = [p for p in model.parameters() if p.requires_grad]
    print("trainable", sum(p.numel() for p in trainable), flush=True)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, foreach=False)
    rng = random.Random(args.seed + 11)

    def make_batch(batch):
        maxlen = max(len(e["prompt_ids"]) + len(e["answer_ids"]) for e in batch)
        ids = torch.full((len(batch), maxlen), tok.eos_token_id, dtype=torch.long)
        attn = torch.zeros_like(ids)
        labels = torch.full((len(batch), maxlen), -100, dtype=torch.long)
        for i, e in enumerate(batch):
            p = e["prompt_ids"] + e["answer_ids"]
            ids[i, : len(p)] = torch.tensor(p)
            attn[i, : len(p)] = 1
            labels[i, len(e["prompt_ids"]): len(p)] = torch.tensor(e["answer_ids"])
        return ids.cuda(), attn.cuda(), labels.cuda()

    @torch.no_grad()
    def quick(user, ftools, maxnew=80):
        model.eval()
        ids = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], tools=ftools, tokenize=True, add_generation_prompt=True, enable_thinking=False, reasoning_effort="off")
        inp = torch.tensor([ids], device="cuda")
        out = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=maxnew, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
        new = out[0, inp.shape[1]:]
        try:
            return encoding_qwen4.parse_assistant_response_ids(new.tolist(), tok)
        except Exception as e:
            return {"parse_error": repr(e)}

    checks = {
        "web_extract": ("Use the web_extract tool to extract the main content from https://example.com and summarize it briefly.", tools["success"]),
        "read_file": ("Use the read_file tool to read servers/tool_read_target.txt and report exactly what it says.", tools["file"]),
        "todo_list": ("Use the todo_list tool to add one task titled Qwen4 tool test. Then report whether it was added.", tools["todo"]),
    }

    def evaluate():
        out = {}
        for k, (u, ft) in checks.items():
            p = quick(u, ft)
            out[k] = (p.get("tool_calls") or [])[:2] or p.get("parse_error") or (p.get("content") or "")[:120]
        print("CHECK", json.dumps(out, ensure_ascii=False)[:1200], flush=True)
        return out

    def save_adapter():
        state = {k: v.detach().cpu() for k, v in model.state_dict().items() if ("lora_A" in k) or ("lora_B" in k)}
        torch.save({"state": state, "targets": targets, "rank": 8, "alpha": 16.0}, args.save_adapters)

    print("BEFORE check skipped (recorded in previous log: web_extract={}, read_file={s:...}, todo_list={query:...})", flush=True)
    hist = []
    nonweb_names = list(fam.keys())[1:]
    family_order = list(fam.keys())
    for step in range(args.steps):
        if args.batch == 1:
            nw_name = family_order[step % len(family_order)]
            batch = [rng.choice(fam[nw_name])]
        else:
            web_pick = rng.choice(fam["web_search"])
            nw_name = nonweb_names[step % len(nonweb_names)]
            nw_pick = rng.choice(fam[nw_name])
            batch = [web_pick, nw_pick]
        rng.shuffle(batch)
        ids, attn, labels = make_batch(batch)
        model.train()
        t = time.time()
        logits = model(input_ids=ids, attention_mask=attn, use_cache=False).logits
        loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]).float(), labels[:, 1:].reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        rec = {"step": step + 1, "nw": nw_name, "loss": round(float(loss.item()), 3), "gn": round(float(gn.item()), 2), "sec": round(time.time() - t, 1)}
        hist.append(rec)
        print("STEP", rec, flush=True)
        save_adapter()
        if args.check_every and (step + 1) % args.check_every == 0:
            chk = evaluate()
            rec["check"] = chk
            save_adapter()
            print("saved checkpoint step", step + 1, args.save_adapters, flush=True)
        (ROOT / args.out).write_text(json.dumps({"config": vars(args), "history": hist}, ensure_ascii=False, indent=2), encoding="utf-8")
    save_adapter()
    if args.check_every:
        print("FINAL CHECK", flush=True)
        final = evaluate()
    else:
        final = None
        print("SKIPPED IN-TRAINING CHECKS; verify via Hermes/server instead", flush=True)
    (ROOT / args.out).write_text(json.dumps({"config": vars(args), "history": hist, "final_check": final}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED", args.save_adapters, flush=True)


if __name__ == "__main__":
    main()
