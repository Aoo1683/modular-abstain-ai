"""Free-generate from a top-24 Qwen4 core with a saved router-only state."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--state", default="results/qwen4_core/router_ft60_state.pt"
    )
    p.add_argument("--question-index", type=int, default=30)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--sample", action="store_true")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--out", default="results/qwen4_core/router_ft60_generation.json")
    args = p.parse_args()
    target = Path(r"C:\looped\models\ecore4b_qwen4core_top24")
    rows = json.loads(
        Path("research/qwen4_core/data/gsm8k_test60.json").read_text(encoding="utf-8")
    )
    row = rows[args.question_index]
    tokenizer = AutoTokenizer.from_pretrained(target, trust_remote_code=True)
    prompt = (
        "Solve this problem carefully. Show your reasoning and finish with a clear "
        "final answer.\n\n" + row["question"]
    )
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=not args.no_thinking,
    )
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    ids = torch.tensor([ids], device="cuda")
    cfg = AutoConfig.from_pretrained(target)
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    t0 = time.time()
    model = Qwen4MoeForCausalLM.from_pretrained(
        target, config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda").eval()
    state = torch.load(args.state, map_location="cpu", weights_only=False)
    res = model.load_state_dict(state, strict=False)
    print("router load missing", len(res.missing_keys), "unexpected", len(res.unexpected_keys), flush=True)
    print("loaded", round(time.time() - t0, 1), "s; prompt", ids.shape[1], "tokens", flush=True)
    t = time.time()
    with torch.no_grad():
        gen_kwargs = dict(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=args.max_new_tokens,
            do_sample=args.sample,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        if args.sample:
            gen_kwargs.update(temperature=args.temperature, top_p=args.top_p)
        if args.repetition_penalty != 1.0:
            gen_kwargs["repetition_penalty"] = args.repetition_penalty
        out = model.generate(**gen_kwargs)
    new = out[0, ids.shape[1] :]
    text = tokenizer.decode(new, skip_special_tokens=True)
    print("GEN_SECONDS", round(time.time() - t, 1), "new_tokens", new.shape[0], flush=True)
    print("GEN>>>", text[:2000], flush=True)
    json.dump(
        {
            "state": args.state,
            "question_index": args.question_index,
            "question": row["question"],
            "gold_answer": row["answer"].split("####")[-1].strip(),
            "pretraining_prompt": prompt,
            "thinking": not args.no_thinking,
            "max_new_tokens": args.max_new_tokens,
            "sample": args.sample,
            "temperature": args.temperature if args.sample else None,
            "top_p": args.top_p if args.sample else None,
            "repetition_penalty": args.repetition_penalty,
            "new_tokens": int(new.shape[0]),
            "seconds": time.time() - t,
            "text": text,
        },
        open(args.out, "w", encoding="utf-8"),
        indent=2,
        ensure_ascii=False,
    )


if __name__ == "__main__":
    main()
