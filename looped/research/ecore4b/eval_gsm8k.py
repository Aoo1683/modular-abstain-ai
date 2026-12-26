"""Held-out GSM8K pilot for the E-CoRe-4B runtime.

Example:
    .venv-rocm\\Scripts\\python.exe research\\ecore4b\\eval_gsm8k.py \
        --mode ecore --start 30 --end 38 --k 3 --max-new-tokens 512
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from ecore4b import ECoRe4B, extract_numeric_answer, normalize_number


def gold_answer(text: str) -> str | None:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    return normalize_number(m.group(1)) if m else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=r"C:\looped\models\Qwen3.5-4B")
    p.add_argument("--data", default="research/qwen4_core/data/gsm8k_test60.json")
    p.add_argument("--start", type=int, default=30)
    p.add_argument("--end", type=int, default=38)
    p.add_argument(
        "--mode",
        choices=["greedy", "sampled", "sc", "ecore"],
        default="ecore",
    )
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--brief", action="store_true")
    p.add_argument(
        "--attn-implementation", default="sdpa", choices=["sdpa", "eager"]
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    rows = json.loads(Path(args.data).read_text(encoding="utf-8"))
    if args.limit:
        rows = rows[: args.limit]
    else:
        rows = rows[args.start : args.end]
    print(f"evaluating {len(rows)} rows mode={args.mode} k={args.k}", flush=True)

    t0 = time.time()
    system = ECoRe4B(args.model, attn_implementation=args.attn_implementation)
    print("model loaded", round(time.time() - t0, 1), "s", flush=True)
    results = []
    correct = 0
    brief_suffix = (
        "\n\nOutput requirements: Do not include any explanation. "
        "Respond with exactly one line: Final answer: <number>."
    )
    for idx, row in enumerate(rows):
        gold = gold_answer(row["answer"])
        question = row["question"] + (brief_suffix if args.brief else "")
        if args.mode == "greedy":
            g = system.generate_single(
                question,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                enable_thinking=not args.no_thinking,
                seed=args.seed + idx,
            )
            ans = extract_numeric_answer(g.text)
            item = {
                "text": g.text,
                "answer": ans,
                "generated": 1,
                "new_tokens": g.new_tokens,
                "elapsed_s": g.elapsed_s,
            }
        elif args.mode == "sampled":
            g = system.generate_single(
                question,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                enable_thinking=not args.no_thinking,
                seed=args.seed + idx * 100,
            )
            ans = extract_numeric_answer(g.text)
            item = {
                "text": g.text,
                "answer": ans,
                "generated": 1,
                "new_tokens": g.new_tokens,
                "elapsed_s": g.elapsed_s,
            }
        else:
            r = system.solve(
                question,
                k=args.k,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                enable_thinking=not args.no_thinking,
                adaptive=(args.mode == "ecore"),
                seed=args.seed + idx * 100,
            )
            ans = r.answer
            item = {
                "answer": r.answer,
                "generated": r.generated,
                "total_new_tokens": r.total_new_tokens,
                "elapsed_s": r.elapsed_s,
                "stop_reason": r.stop_reason,
                "candidates": r.candidates,
            }
        ok = ans is not None and ans == gold
        correct += int(ok)
        item.update(
            {"index": args.start + idx, "gold": gold, "correct": ok}
        )
        results.append(item)
        print(
            f"[{idx+1}/{len(rows)}] qidx={args.start+idx} pred={ans} gold={gold} "
            f"ok={ok} acc={correct/(idx+1):.3f} gen={item.get('generated', 1)} "
            f"tok={item.get('total_new_tokens', item.get('new_tokens'))} "
            f"elapsed={time.time()-t0:.1f}s",
            flush=True,
        )
    summary = {
        "config": vars(args) | {"output": str(args.output)},
        "n": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows),
        "total_elapsed_s": time.time() - t0,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"FINAL {correct}/{len(rows)} = {correct/len(rows):.3f} "
        f"elapsed {time.time()-t0:.1f}s -> {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
