"""Score the extracted Qwen4-35B top-24 core (and router-calibrated version)
on the same reasoning/commonsense/language triad used for Qwen3.5-4B.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM
from transformers.utils import logging as hf_logging

from eval_triad import score_items, summarize

hf_logging.set_verbosity_error()


def main():
    target = Path(r"C:\looped\models\ecore4b_qwen4core_top24")
    data = json.loads(
        Path("research/minimal_core/data/probe_triad.json").read_text(encoding="utf-8")
    )
    items = data["items"]
    tok = AutoTokenizer.from_pretrained(target, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    print("letter ids", {L: tok.encode(L, add_special_tokens=False)[:3] for L in "ABCD"})
    cfg = AutoConfig.from_pretrained(target)
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    print("loading top24...", flush=True)
    t0 = time.time()
    model = Qwen4MoeForCausalLM.from_pretrained(
        target, config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda").eval()
    model.reset_kernels()
    print("loaded", round(time.time() - t0, 1), "s", flush=True)

    all_out = {}
    for name, state_path in [
        ("top24_base", None),
        ("top24_router_ft60", "results/qwen4_core/router_ft60_state.pt"),
    ]:
        if state_path is not None:
            state = torch.load(state_path, map_location="cpu", weights_only=False)
            res = model.load_state_dict(state, strict=False)
            print("loaded router state", name, "unexpected", len(res.unexpected_keys), flush=True)
        t = time.time()
        results = score_items(model, tok, items, batch_size=2)
        s = summarize(results)
        all_out[name] = {"summary": s, "results": results}
        print(
            name,
            json.dumps(
                {k: (round(v["accuracy"], 3), round(v["p_correct"], 3)) for k, v in s.items()}
            ),
            "time", round(time.time() - t, 1),
            flush=True,
        )
        Path("results/minimal_core/qwen4_35b_core_triad.json").write_text(
            json.dumps(all_out, indent=2), encoding="utf-8"
        )
    print("WROTE results/minimal_core/qwen4_35b_core_triad.json", flush=True)


if __name__ == "__main__":
    main()
