"""Collect real router usage from the streamed Qwen4-35B core on reasoning text.

This is activation calibration for expert selection, not distillation: no
teacher outputs are trained on and no student dataset is generated.  The full
35B core is run once over tokenized GSM8K questions + gold rationales with
PLE disabled (the n-gram tables are absent locally).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

from stream_forward import StreamedQwen4Core

hf_logging.set_verbosity_error()


def build_calibration_ids(
    tokenizer, rows: list[dict], *, max_tokens: int
) -> tuple[torch.Tensor, dict]:
    ids: list[int] = []
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("tokenizer.eos_token_id is None")
    used = 0
    for row in rows:
        answer = row["answer"]
        answer = re.sub(r"<<.*?>>", "", answer).strip()
        answer = answer.replace("####", "Final answer:")
        messages = [
            {
                "role": "user",
                "content": (
                    "Solve this problem carefully. Show your reasoning and finish "
                    "with a clear final answer.\n\n" + row["question"]
                ),
            },
            {"role": "assistant", "content": answer},
        ]
        toks = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=True,
        )
        if isinstance(toks, dict):
            toks = toks["input_ids"]
        if len(ids) + len(toks) > max_tokens:
            remaining = max_tokens - len(ids)
            if remaining > 16:
                ids.extend(toks[:remaining])
                used += 1
            break
        ids.extend(toks)
        ids.append(eos)
        used += 1
    meta = {
        "examples_used": used,
        "n_tokens": len(ids),
        "source": "GSM8K test (OpenAI grade-school-math), gold rationales",
        "mode": "teacher-forced reasoning text; PLE disabled",
    }
    return torch.tensor([ids], dtype=torch.long), meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=r"D:\cale_weights\qwen4_35b")
    p.add_argument(
        "--data",
        default="research/qwen4_core/data/gsm8k_test60.json",
    )
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument(
        "--out",
        default="research/qwen4_core/router_calibration.pt",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--checkpoint-dir", default="research/qwen4_core/cal_checkpoint")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    rows = json.loads(Path(args.data).read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    ids, meta = build_calibration_ids(tokenizer, rows, max_tokens=args.max_tokens)
    print("calibration tokens", ids.shape, meta, flush=True)

    t0 = time.time()
    core = StreamedQwen4Core(
        args.model_path,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
    )
    print("streamer ready", round(time.time() - t0, 1), flush=True)
    try:
        if args.resume:
            core.resume_forward(ids)
        else:
            core.reset_checkpoint()
            core.forward(ids, checkpoint_dir=args.checkpoint_dir)
        counts = core.counts.cpu()
        weight_sums = core.weight_sums.cpu()
        coverage = {}
        for k in (8, 16, 24, 32, 48, 64, 96, 128):
            cov = []
            for layer in range(counts.shape[0]):
                total = counts[layer].sum().item()
                if total <= 0:
                    cov.append(0.0)
                    continue
                top = torch.topk(counts[layer], k=min(k, counts.shape[1])).values
                cov.append(float(top.sum().item() / total))
            coverage[str(k)] = {
                "mean": float(sum(cov) / len(cov)),
                "min": float(min(cov)),
                "per_layer": cov,
            }
        out = {
            "counts": counts,
            "weight_sums": weight_sums,
            "coverage_by_topk": coverage,
            "meta": meta,
            "layer_times_s": core.layer_times,
        }
        torch.save(out, args.out)
        summary = {"meta": meta, "coverage_by_topk": coverage}
        Path(args.out).with_suffix(".json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print("saved", args.out)
        for k, v in coverage.items():
            print(f"top-{k:>3s}: mean coverage {v['mean']:.3f} min {v['min']:.3f}")
    finally:
        core.close()


if __name__ == "__main__":
    main()
