"""Train a small model on the permutation-composition task.

Example (after ``pip install -e .``):

    python -m ecore_lite.train_permutation --kind rlt --steps 3000 \
        --out results/permutation/rlt_s0.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .models import build_model, count_parameters
from .permutation_task import PermutationTask, per_length_accuracy


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["ffn", "looped", "looped_moe", "rlt"], required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=128)
    p.add_argument("--loops", type=int, default=8)
    p.add_argument("--n-experts", type=int, default=4)
    p.add_argument("--aux-coef", type=float, default=0.01)
    p.add_argument("--max-pos", type=int, default=64)
    p.add_argument("--n-symbols", type=int, default=5)
    p.add_argument("--n-ops", type=int, default=4)
    p.add_argument("--family", choices=["adjacent_swaps", "random"], default="adjacent_swaps")
    p.add_argument("--generator-seed", type=int, default=7)
    p.add_argument("--train-min", type=int, default=1)
    p.add_argument("--train-max", type=int, default=8)
    p.add_argument(
        "--test-lengths",
        type=int,
        nargs="+",
        default=[1, 2, 4, 6, 8, 9, 10, 12, 16],
    )
    p.add_argument("--examples-per-length", type=int, default=512)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument(
        "--device",
        default="cpu",
        help="'cpu', 'cuda' (ROCm PyTorch also uses 'cuda'), or 'auto'",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--save-model",
        type=Path,
        default=None,
        help="optional checkpoint path (state_dict on CPU plus config)",
    )
    p.add_argument("--no-save", action="store_true")
    return p


def lr_at(step: int, total: int, base: float, warmup_frac: float) -> float:
    warmup = max(1, int(total * warmup_frac))
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def main() -> None:
    args = make_parser().parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA/ROCm device requested but torch.cuda.is_available() is false")
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    set_seed(args.seed)
    task = PermutationTask(
        n_symbols=args.n_symbols,
        n_ops=args.n_ops,
        family=args.family,
        generator_seed=args.generator_seed,
    )
    torch.manual_seed(args.seed)
    model = build_model(
        args.kind,
        task.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        loops=args.loops,
        n_experts=args.n_experts,
        max_pos=args.max_pos,
    ).to(device)
    n_params = count_parameters(model)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    gen = torch.Generator().manual_seed(1000 + args.seed)
    t0 = time.time()
    history: list[dict] = []
    last_prints = 0
    for step in range(args.steps):
        cur_lr = lr_at(step, args.steps, args.lr, args.warmup_frac)
        for group in opt.param_groups:
            group["lr"] = cur_lr
        batch = task.sample(
            args.batch_size,
            args.train_min,
            args.train_max,
            generator=gen,
            device=device,
        )
        logits, aux = model(batch.tokens, batch.query_pos)
        loss = F.cross_entropy(logits, batch.target)
        total_loss = loss
        if aux is not None and args.aux_coef:
            total_loss = total_loss + args.aux_coef * aux
        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if (step + 1) % args.log_every == 0 or step == args.steps - 1:
            rec = {
                "step": step + 1,
                "loss": float(loss.detach()),
                "aux": None if aux is None else float(aux.detach()),
                "lr": cur_lr,
                "elapsed_s": round(time.time() - t0, 2),
                "acc": float((logits.argmax(-1) == batch.target).float().mean()),
            }
            history.append(rec)
            print(
                f"[{args.kind} seed={args.seed}] step {step + 1}/{args.steps} "
                f"loss {rec['loss']:.4f} acc {rec['acc']:.3f} "
                f"aux {rec['aux'] if rec['aux'] is None else round(rec['aux'], 3)} "
                f"elapsed {rec['elapsed_s']}s",
                flush=True,
            )
    train_elapsed = time.time() - t0
    test_lengths = sorted(set(args.test_lengths + [args.train_max]))
    accs = per_length_accuracy(
        model,
        task,
        test_lengths,
        examples_per_length=args.examples_per_length,
        seed=20261225 + args.seed,
        device=device,
    )

    result = {
        "config": {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in vars(args).items()
            if k not in ("out", "no_save")
        },
        "n_parameters": n_params,
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
        ),
        "torch_version": torch.__version__,
        "torch_hip": getattr(torch.version, "hip", None),
        "train_elapsed_s": round(train_elapsed, 2),
        "history": history,
        "accuracy_by_length": {str(k): v for k, v in accs.items()},
        "in_distribution_mean_accuracy": float(
            sum(v for k, v in accs.items() if k <= args.train_max)
            / sum(1 for k in accs if k <= args.train_max)
        ),
        "ood_mean_accuracy": (
            float(
                sum(v for k, v in accs.items() if k > args.train_max)
                / sum(1 for k in accs if k > args.train_max)
            )
            if any(k > args.train_max for k in accs)
            else None
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.save_model is not None:
        args.save_model.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": {k: v for k, v in vars(args).items() if k not in ("out", "no_save", "save_model")},
            },
            args.save_model,
        )
    print(f"WROTE {args.out}")
    print(json.dumps({k: result[k] for k in ["n_parameters", "accuracy_by_length"]}, indent=2))


if __name__ == "__main__":
    main()
