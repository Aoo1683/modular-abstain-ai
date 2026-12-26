"""One-shot command line interface for E-CoRe-4B."""
from __future__ import annotations

import argparse
import json
import time

from . import ECoRe4B


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("question")
    p.add_argument("--model", default=r"C:\looped\models\Qwen3.5-4B")
    p.add_argument("--mode", choices=["greedy", "ecore"], default="ecore")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--brief", action="store_true")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    question = args.question
    if args.brief:
        question += (
            "\n\nOutput requirements: Do not include any explanation. "
            "Respond with exactly one line: Final answer: <number>."
        )
    t0 = time.time()
    system = ECoRe4B(args.model)
    if args.mode == "greedy":
        g = system.generate_single(
            question,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            enable_thinking=not args.no_thinking,
            seed=args.seed,
        )
        print(g.text)
        print(
            json.dumps(
                {"new_tokens": g.new_tokens, "elapsed_s": g.elapsed_s},
                ensure_ascii=False,
            )
        )
    else:
        r = system.solve(
            question,
            k=args.k,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            enable_thinking=not args.no_thinking,
            adaptive=True,
            seed=args.seed,
        )
        print(json.dumps(
            {
                "answer": r.answer,
                "generated": r.generated,
                "total_new_tokens": r.total_new_tokens,
                "elapsed_s": r.elapsed_s,
                "stop_reason": r.stop_reason,
                "candidates": [
                    {"answer": c["answer"], "new_tokens": c["new_tokens"]}
                    for c in r.candidates
                ],
            },
            indent=2,
            ensure_ascii=False,
        ))
    print(f"# total wall {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
