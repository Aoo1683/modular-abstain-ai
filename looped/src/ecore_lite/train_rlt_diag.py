"""Train RLT-lite on S5 with recurrence diagnostics and stabilization knobs.

The default configuration and seed initialization match the original
width-128 runs in ``train_permutation.py``. New outputs must be written under
``results/rlt_stabilize`` (or another new directory); existing results are
never intentionally overwritten.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

from .models import RLTLite, count_parameters
from .permutation_task import PermutationTask, per_length_accuracy
from .rlt_diagnostics import (
    gradient_norms,
    milestones_from_probes,
    summarize_trace,
    trace_probe,
)
from .train_permutation import lr_at, set_seed


def _default_probe_steps(total: int) -> list[int]:
    """Dense early probes, sparse late probes, always including 0 and total."""
    if total <= 0:
        return [0]
    if total >= 1000:
        values = set(range(0, min(1000, total) + 1, 100))
        values.update(range(1250, total + 1, 250))
    elif total >= 200:
        values = set(range(0, total + 1, 50))
    elif total >= 20:
        values = set(range(0, total + 1, 10))
    else:
        values = set(range(0, total + 1))
    values.add(total)
    return sorted(v for v in values if 0 <= v <= total)


def _default_trace_steps(total: int) -> list[int]:
    if total <= 0:
        return [0]
    values = {0, total}
    for fraction in (0.04, 0.2, 0.4, 0.7):
        values.add(int(round(total * fraction)))
    return sorted(v for v in values if 0 <= v <= total)


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--max-pos", type=int, default=64)
    p.add_argument("--n-symbols", type=int, default=5)
    p.add_argument("--n-ops", type=int, default=4)
    p.add_argument(
        "--family", choices=["adjacent_swaps", "random"], default="adjacent_swaps"
    )
    p.add_argument("--generator-seed", type=int, default=7)
    p.add_argument("--train-min", type=int, default=1)
    p.add_argument("--train-max", type=int, default=8)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--threads", type=int, default=6)

    # Isolated stabilization knobs. Defaults reproduce the original RLT-lite.
    p.add_argument("--init-scale", type=float, default=1.0)
    p.add_argument("--gate-bias-init", type=float, default=0.0)
    p.add_argument("--state-norm-mode", choices=["none", "carry"], default="none")

    # Diagnostics. Passing explicit lists also lets cheap intervention runs skip
    # most dense probes while keeping the same training configuration.
    p.add_argument("--probe-steps", type=int, nargs="+", default=None)
    p.add_argument("--trace-steps", type=int, nargs="+", default=None)
    p.add_argument("--probe-examples", type=int, default=64)
    p.add_argument("--probe-batch-size", type=int, default=64)
    p.add_argument(
        "--probe-id-lengths", type=int, nargs="+", default=list(range(1, 9))
    )
    p.add_argument("--probe-ood-lengths", type=int, nargs="+", default=[9, 10, 12, 16])
    p.add_argument("--trace-lengths", type=int, nargs="+", default=[8, 16])
    p.add_argument("--probe-seed", type=int, default=777001)
    p.add_argument(
        "--final-lengths",
        type=int,
        nargs="+",
        default=[1, 2, 4, 6, 8, 9, 10, 12, 16],
    )
    p.add_argument("--final-examples-per-length", type=int, default=512)

    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save-model", type=Path, default=None)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p


def main() -> None:
    args = make_parser().parse_args()
    if args.out.exists() and not args.overwrite:
        raise SystemExit(f"refusing to overwrite existing output: {args.out}")
    if args.save_model is not None and args.save_model.exists() and not args.overwrite:
        raise SystemExit(f"refusing to overwrite existing checkpoint: {args.save_model}")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA/ROCm device requested but torch.cuda.is_available() is false")
    if device.type == "cpu":
        torch.set_num_threads(args.threads)

    probe_steps = (
        sorted(set(args.probe_steps))
        if args.probe_steps is not None
        else _default_probe_steps(args.steps)
    )
    trace_steps = (
        sorted(set(args.trace_steps))
        if args.trace_steps is not None
        else _default_trace_steps(args.steps)
    )
    if any(step < 0 or step > args.steps for step in probe_steps + trace_steps):
        raise SystemExit("probe/trace steps must lie in [0, steps]")
    checkpoints = sorted(set(probe_steps) | set(trace_steps))
    probe_steps_set = set(probe_steps)
    trace_steps_set = set(trace_steps)
    probe_lengths = sorted(set(args.probe_id_lengths + args.probe_ood_lengths))
    if any(length > args.max_pos for length in probe_lengths):
        raise SystemExit("probe length exceeds max_pos")

    set_seed(args.seed)
    task = PermutationTask(
        n_symbols=args.n_symbols,
        n_ops=args.n_ops,
        family=args.family,
        generator_seed=args.generator_seed,
    )
    torch.manual_seed(args.seed)
    model = RLTLite(
        task.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_pos=args.max_pos,
        gate_bias_init=args.gate_bias_init,
        init_scale=args.init_scale,
        state_norm_mode=args.state_norm_mode,
    ).to(device)
    n_params = count_parameters(model)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    generator = torch.Generator().manual_seed(1000 + args.seed)
    timing = {"train_steps_s": 0.0, "probe_eval_s": 0.0, "final_eval_s": 0.0}
    total_t0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    checkpoints_out: list[dict[str, Any]] = []

    def run_checkpoint(step: int) -> None:
        before = time.perf_counter()
        rec: dict[str, Any] = {"step": int(step)}
        if step in probe_steps_set:
            accs = per_length_accuracy(
                model,
                task,
                probe_lengths,
                examples_per_length=args.probe_examples,
                batch_size=args.probe_batch_size,
                seed=args.probe_seed,
                device=device,
            )
            acc_by_length = {str(k): float(v) for k, v in accs.items()}
            id_values = [accs[k] for k in args.probe_id_lengths]
            ood_values = [accs[k] for k in args.probe_ood_lengths]
            rec.update(
                {
                    "examples_per_length": args.probe_examples,
                    "accuracy_by_length": acc_by_length,
                    "id_mean_accuracy": float(sum(id_values) / len(id_values)),
                    "id_min_accuracy": float(min(id_values)),
                    "ood_mean_accuracy": float(sum(ood_values) / len(ood_values)),
                    "all_id_100": bool(min(id_values) >= 1.0),
                    "ood_gt_90": bool(sum(ood_values) / len(ood_values) > 0.9),
                }
            )
        if step in trace_steps_set:
            rec["traces"] = {}
            for length in args.trace_lengths:
                rec["traces"][str(length)] = trace_probe(
                    model,
                    task,
                    length,
                    examples=args.probe_examples,
                    seed=args.probe_seed,
                    device=device,
                )
        timing["probe_eval_s"] += time.perf_counter() - before
        checkpoints_out.append(rec)

    if 0 in checkpoints:
        run_checkpoint(0)

    train_trace_snapshots: list[dict[str, Any]] = []
    for step in range(args.steps):
        step_t0 = time.perf_counter()
        cur_lr = lr_at(step, args.steps, args.lr, args.warmup_frac)
        for group in opt.param_groups:
            group["lr"] = cur_lr
        batch = task.sample(
            args.batch_size,
            args.train_min,
            args.train_max,
            generator=generator,
            device=device,
        )
        collect_trace = (step + 1) in trace_steps_set
        if collect_trace:
            logits, aux, raw_trace = model(
                batch.tokens, batch.query_pos, return_diagnostics=True
            )
        else:
            raw_trace = None
            logits, aux = model(batch.tokens, batch.query_pos)
        loss = F.cross_entropy(logits, batch.target)
        total_loss = loss
        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        grad_stats = gradient_norms(model) if collect_trace else None
        clip_return = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        timing["train_steps_s"] += time.perf_counter() - step_t0

        if collect_trace:
            train_trace_snapshots.append(
                {
                    "step": step + 1,
                    "lr": cur_lr,
                    "loss": float(loss.detach()),
                    "batch_acc": float((logits.argmax(-1) == batch.target).float().mean()),
                    "batch_max_length": int(batch.query_pos.max().item()) - 1,
                    "trace": summarize_trace(raw_trace),
                    "grad_norms": grad_stats,
                    "clip_total_norm_return": float(clip_return),
                }
            )
        if (step + 1) % args.log_every == 0 or step == args.steps - 1:
            rec: dict[str, Any] = {
                "step": step + 1,
                "loss": float(loss.detach()),
                "aux": None,
                "lr": cur_lr,
                "elapsed_s": round(time.perf_counter() - total_t0, 2),
                "acc": float((logits.argmax(-1) == batch.target).float().mean()),
            }
            if collect_trace and train_trace_snapshots:
                snap = train_trace_snapshots[-1]
                rec.update(
                    {
                        "train_gate_mean": snap["trace"]["aggregate"][
                            "gate_mean_mean_over_steps"
                        ],
                        "train_grad_total_l2": snap["grad_norms"]["total_l2"],
                    }
                )
                snap["loss"] = rec["loss"]
                snap["batch_acc"] = rec["acc"]
            history.append(rec)
            print(
                f"[rlt-diag seed={args.seed}] step {step + 1}/{args.steps} "
                f"loss {rec['loss']:.5f} acc {rec['acc']:.3f} "
                f"lr {cur_lr:.2e} elapsed {rec['elapsed_s']}s",
                flush=True,
            )
        if step + 1 in checkpoints:
            run_checkpoint(step + 1)
            cp = checkpoints_out[-1]
            if "accuracy_by_length" in cp:
                print(
                    f"[probe seed={args.seed} step={step + 1}] "
                    f"ID min {cp['id_min_accuracy']:.3f} "
                    f"OOD {cp['ood_mean_accuracy']:.3f}",
                    flush=True,
                )

    final_t0 = time.perf_counter()
    final_lengths = sorted(set(args.final_lengths + [args.train_max]))
    accs = per_length_accuracy(
        model,
        task,
        final_lengths,
        examples_per_length=args.final_examples_per_length,
        batch_size=args.eval_batch_size,
        seed=20261225 + args.seed,
        device=device,
    )
    timing["final_eval_s"] = time.perf_counter() - final_t0
    timing["total_s"] = time.perf_counter() - total_t0
    accuracy_by_length = {str(k): v for k, v in accs.items()}
    id_final = [v for k, v in accs.items() if k <= args.train_max]
    ood_final = [v for k, v in accs.items() if k > args.train_max]
    milestones = milestones_from_probes(
        checkpoints_out, args.probe_id_lengths, args.probe_ood_lengths
    )
    result: dict[str, Any] = {
        "config": {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in vars(args).items()
            if k not in ("out", "no_save", "save_model", "overwrite")
        },
        "n_parameters": n_params,
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
        ),
        "torch_version": torch.__version__,
        "torch_hip": getattr(torch.version, "hip", None),
        "train_elapsed_s": round(timing["train_steps_s"], 2),
        "timing": {k: round(v, 2) for k, v in timing.items()},
        "history": history,
        "accuracy_by_length": accuracy_by_length,
        "in_distribution_mean_accuracy": float(sum(id_final) / len(id_final)),
        "ood_mean_accuracy": float(sum(ood_final) / len(ood_final)) if ood_final else None,
        "diagnostics": {
            "protocol": {
                "probe_steps": probe_steps,
                "trace_steps": trace_steps,
                "probe_examples_per_length": args.probe_examples,
                "probe_id_lengths": args.probe_id_lengths,
                "probe_ood_lengths": args.probe_ood_lengths,
                "trace_lengths": args.trace_lengths,
                "probe_seed": args.probe_seed,
                "final_examples_per_length": args.final_examples_per_length,
                "final_eval_seed": 20261225 + args.seed,
                "milestone_definitions": {
                    "first_id_all_100_step": "first probe (resolution = probe grid) where every ID length has validation accuracy 1.0 on probe examples",
                    "first_ood_mean_gt_90_step": "first probe whose mean accuracy over OOD probe lengths is > 0.9",
                },
            },
            "checkpoints": checkpoints_out,
            "train_trace_snapshots": train_trace_snapshots,
            "milestones": milestones,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.save_model is not None and not args.no_save:
        args.save_model.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": {
                    k: v.detach().cpu() for k, v in model.state_dict().items()
                },
                "config": {k: v for k, v in vars(args).items() if k not in ("out", "no_save", "save_model", "overwrite")},
            },
            args.save_model,
        )
    print(f"WROTE {args.out}")
    print(
        json.dumps(
            {
                "n_parameters": n_params,
                "accuracy_by_length": accuracy_by_length,
                "in_distribution_mean_accuracy": result["in_distribution_mean_accuracy"],
                "ood_mean_accuracy": result["ood_mean_accuracy"],
                "milestones": milestones,
                "timing": result["timing"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
