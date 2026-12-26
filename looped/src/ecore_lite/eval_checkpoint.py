"""Evaluate a saved ecore_lite checkpoint at chosen sequence lengths."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .models import build_model
from .permutation_task import PermutationTask, per_length_accuracy


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--lengths", type=int, nargs="+", required=True)
    p.add_argument("--examples-per-length", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=987654)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    c = ckpt["config"]
    task = PermutationTask(
        n_symbols=c.get("n_symbols", 5),
        n_ops=c.get("n_ops", 4),
        family=c.get("family", "adjacent_swaps"),
        generator_seed=c.get("generator_seed", 7),
    )
    model = build_model(
        c["kind"],
        task.vocab_size,
        d_model=c["d_model"],
        n_heads=c["n_heads"],
        d_ff=c["d_ff"],
        loops=c["loops"],
        n_experts=c["n_experts"],
        max_pos=c.get("max_pos", 64),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    acc = per_length_accuracy(
        model,
        task,
        args.lengths,
        examples_per_length=args.examples_per_length,
        batch_size=args.batch_size,
        seed=args.seed,
        device=device,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({str(k): float(v) for k, v in acc.items()}, indent=2),
            encoding="utf-8",
        )
    print(json.dumps({str(k): float(v) for k, v in acc.items()}, indent=2))


if __name__ == "__main__":
    main()
