"""Train a HANGUL-CORE state-transition core on Korean-grounded symbols.

This is the first vertical slice of the modular Korean thinking system.  A
Korean prompt is parsed by an external knowledge layer into operation ids; the
learned core predicts the state trace; a Korean realizer writes the thought and
answer; an independent verifier checks the result.  The core is never trained
on Korean text or English strings directly.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .cores import build_core, count_parameters
from .branch_data import load_branch_benchmark
from .bracket_data import load_bracket_benchmark, sample_bracket_core_batch
from .number_data import load_number_benchmark
from .data import (
    CoreSequence,
    core_sequences_from_examples,
    load_color_benchmark,
    pad_core_sequences,
    sample_color_core_batch,
)
from .evaluation import evaluate_color_system, evaluate_core
from .knowledge import load_knowledge
from .orchestrator import HangulCoreSystem


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def lr_at(step: int, total: int, base: float, warmup_frac: float) -> float:
    warmup = max(1, int(total * warmup_frac))
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--core", choices=["gru", "rlt"], required=True)
    p.add_argument(
        "--task",
        choices=["color", "branch", "number", "bracket"],
        default="color",
        help="color = color_rewrite; branch = conditional color/door; number = mod-10 counting; bracket = bracket-depth working memory",
    )
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train-min", type=int, default=1)
    p.add_argument("--train-max", type=int, default=8)
    p.add_argument(
        "--train-source", choices=["synthetic", "benchmark"], default="synthetic"
    )
    p.add_argument(
        "--supervision",
        choices=["full", "final"],
        default="full",
        help="full: supervise every state after each op; final: only the last state",
    )
    p.add_argument("--train-per-length", type=int, default=48)
    p.add_argument("--eval-per-answer", type=int, default=16)
    p.add_argument("--data-seed", type=int, default=20261226)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument(
        "--threads",
        type=int,
        default=1,
        help="CPU threads (tiny GRU state cores are usually fastest with 1)",
    )
    # Core architecture knobs.
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=128)
    p.add_argument("--max-pos", type=int, default=32)
    p.add_argument("--init-scale", type=float, default=0.5)
    p.add_argument("--gate-bias-init", type=float, default=0.0)
    p.add_argument("--state-norm-mode", choices=["none", "carry"], default="none")
    p.add_argument("--knowledge", type=Path, default=Path("knowledge/ko_color_v1.json"))
    p.add_argument("--benchmark-style", choices=["compact", "natural"], default="compact")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save-model", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    return p


def _model_kwargs_from_args(args: argparse.Namespace) -> dict[str, Any]:
    if args.core == "gru":
        return {
            "d_model": args.d_model,
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
        }
    return {
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "d_ff": args.d_ff,
        "max_pos": args.max_pos,
        "init_scale": args.init_scale,
        "gate_bias_init": args.gate_bias_init,
        "state_norm_mode": args.state_norm_mode,
    }


def _batch_loss(
    core,
    batch: dict[str, torch.Tensor],
    *,
    supervision: str = "full",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = core(batch["start_state"], batch["op_ids"], batch["lengths"])
    b, lmax = batch["op_ids"].shape
    mask = torch.arange(lmax, device=logits.device).unsqueeze(0) < batch["lengths"].unsqueeze(1)
    if supervision == "final":
        rows = torch.arange(b, device=logits.device)
        train_mask = torch.zeros_like(mask)
        train_mask[rows, batch["lengths"].long() - 1] = True
    elif supervision == "full":
        train_mask = mask
    else:
        raise ValueError(f"unknown supervision mode: {supervision!r}")
    loss = F.cross_entropy(logits[train_mask], batch["targets"][train_mask])
    return loss, logits, train_mask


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
        raise SystemExit("CUDA/ROCm requested but torch.cuda.is_available() is false")
    if device.type == "cpu":
        torch.set_num_threads(args.threads)

    set_seed(args.seed)
    knowledge = load_knowledge(args.knowledge)
    benchmark_loader = {
        "color": load_color_benchmark,
        "branch": load_branch_benchmark,
        "number": load_number_benchmark,
        "bracket": load_bracket_benchmark,
    }[args.task]
    core = build_core(
        args.core,
        knowledge.n_states,
        knowledge.n_operations,
        **_model_kwargs_from_args(args),
    ).to(device)
    n_parameters = count_parameters(core)

    benchmark = benchmark_loader(
        style=args.benchmark_style,
        data_seed=args.data_seed,
        train_per_length=args.train_per_length,
        eval_per_answer=args.eval_per_answer,
    )
    train_sequences = core_sequences_from_examples(benchmark.train, knowledge)
    id_sequences = core_sequences_from_examples(benchmark.id_eval, knowledge)
    ood_sequences = core_sequences_from_examples(benchmark.ood_eval, knowledge)
    if any(seq.length > args.max_pos - 1 for seq in ood_sequences) and args.core == "rlt":
        raise SystemExit(
            f"OOD length {max(s.length for s in ood_sequences)} needs max_pos >= "
            f"{max(s.length for s in ood_sequences) + 1}"
        )

    optimizer = torch.optim.AdamW(
        core.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )
    train_generator = torch.Generator().manual_seed(30000 + args.seed)
    sample_generator = torch.Generator().manual_seed(40000 + args.seed)
    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    probes: list[dict[str, Any]] = []
    timing_train = 0.0
    timing_probe = 0.0

    def run_probe(step: int) -> None:
        nonlocal timing_probe
        started = time.perf_counter()
        id_core = evaluate_core(
            core, id_sequences, batch_size=args.eval_batch_size, device=device
        )
        ood_core = evaluate_core(
            core, ood_sequences, batch_size=args.eval_batch_size, device=device
        )
        timing_probe += time.perf_counter() - started
        rec = {
            "step": int(step),
            "id_core": id_core,
            "ood_core": ood_core,
        }
        probes.append(rec)
        print(
            f"[probe {args.core} seed={args.seed} step={step}] "
            f"ID ans {id_core['overall']['answer_accuracy']:.3f} "
            f"OOD ans {ood_core['overall']['answer_accuracy']:.3f} "
            f"OOD thought {ood_core['overall']['thought_exact_accuracy']:.3f}",
            flush=True,
        )

    if args.eval_every > 0:
        run_probe(0)

    for step in range(args.steps):
        step_started = time.perf_counter()
        cur_lr = lr_at(step, args.steps, args.lr, args.warmup_frac)
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        if args.train_source == "synthetic":
            if args.task == "bracket":
                batch = sample_bracket_core_batch(
                    knowledge, args.batch_size, args.train_min, args.train_max,
                    generator=sample_generator, device=device,
                )
            else:
                batch = sample_color_core_batch(
                    knowledge,
                    args.batch_size,
                    args.train_min,
                    args.train_max,
                    generator=sample_generator,
                    device=device,
                )
        else:
            indices = torch.randint(
                0,
                len(train_sequences),
                (args.batch_size,),
                generator=train_generator,
            ).tolist()
            padded = pad_core_sequences([train_sequences[i] for i in indices])
            batch = {key: value.to(device) for key, value in padded.items()}

        loss, logits, mask = _batch_loss(core, batch, supervision=args.supervision)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        clip_return = torch.nn.utils.clip_grad_norm_(core.parameters(), args.grad_clip)
        optimizer.step()
        timing_train += time.perf_counter() - step_started

        if (step + 1) % args.log_every == 0 or step == args.steps - 1:
            with torch.inference_mode():
                pred = logits.argmax(dim=-1)
                acc = (pred[mask] == batch["targets"][mask]).float().mean().item()
            rec = {
                "step": step + 1,
                "loss": float(loss.detach()),
                "state_token_accuracy": float(acc),
                "lr": cur_lr,
                "grad_norm_before_clip": float(clip_return),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            history.append(rec)
            print(
                f"[train {args.core} seed={args.seed}] step {step + 1}/{args.steps} "
                f"loss {rec['loss']:.4f} state_acc {acc:.3f} "
                f"grad {rec['grad_norm_before_clip']:.2f} elapsed {rec['elapsed_s']}s",
                flush=True,
            )
        if args.eval_every > 0 and (step + 1) % args.eval_every == 0:
            run_probe(step + 1)

    # Final raw-core metrics.
    final_id_core = evaluate_core(
        core, id_sequences, batch_size=args.eval_batch_size, device=device
    )
    final_ood_core = evaluate_core(
        core, ood_sequences, batch_size=args.eval_batch_size, device=device
    )
    # End-to-end Korean-prompt -> Korean-thought/answer -> verifier evaluation.
    system = HangulCoreSystem(knowledge, core, device=device)
    system_id = evaluate_color_system(system, benchmark.id_eval)
    system_ood = evaluate_color_system(system, benchmark.ood_eval)

    # Also test the natural full-sentence Korean prompt style with the same core
    # and same external knowledge layer (no retraining).
    natural_benchmark = benchmark_loader(
        style="natural",
        data_seed=args.data_seed,
        train_per_length=args.train_per_length,
        eval_per_answer=args.eval_per_answer,
    )
    natural_id = evaluate_color_system(system, natural_benchmark.id_eval)
    natural_ood = evaluate_color_system(system, natural_benchmark.ood_eval)

    # Small qualitative examples (gold metadata is included only here for report).
    samples: list[dict[str, Any]] = []
    for split, examples in (("id", benchmark.id_eval), ("ood", benchmark.ood_eval)):
        for example in examples[:2]:
            answer = system.answer(example.prompt)
            samples.append(
                {
                    "split": split,
                    "example_id": example.id,
                    "prompt": example.prompt,
                    "gold_completion": example.completion,
                    "completion": answer.completion,
                    "verified": answer.ok,
                    "state_token_accuracy": float(
                        sum(
                            knowledge.state_id(a) == knowledge.state_id(b)
                            for a, b in zip(
                                [knowledge.state_name(i) for i in answer.predicted_state_ids],
                                example.state_trace,
                            )
                        )
                    )
                    / len(example.state_trace),
                }
            )

    timing_total = time.perf_counter() - t0
    result: dict[str, Any] = {
        "experiment": "hangul_core_v0_modular_state_thinker",
        "config": {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in vars(args).items()
            if k not in ("out", "overwrite", "save_model")
        },
        "knowledge": knowledge.to_dict(),
        "core": {"core_type": args.core, "n_parameters": n_parameters},
        "n_parameters": n_parameters,
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
        ),
        "torch_version": torch.__version__,
        "timing": {
            "train_s": round(timing_train, 3),
            "probe_s": round(timing_probe, 3),
            "total_s": round(timing_total, 3),
        },
        "history": history,
        "probes": probes,
        "evaluation": {
            "core": {"id": final_id_core, "ood": final_ood_core},
            "end_to_end_compact": {"id": system_id, "ood": system_ood},
            "end_to_end_natural": {"id": natural_id, "ood": natural_ood},
        },
        "summary": {
            "core_id_answer": final_id_core["overall"]["answer_accuracy"],
            "core_id_thought": final_id_core["overall"]["thought_exact_accuracy"],
            "core_ood_answer": final_ood_core["overall"]["answer_accuracy"],
            "core_ood_thought": final_ood_core["overall"]["thought_exact_accuracy"],
            "system_id_verified": system_id["overall"]["verified_rate"],
            "system_id_answer": system_id["overall"]["answer_accuracy"],
            "system_ood_verified": system_ood["overall"]["verified_rate"],
            "system_ood_answer": system_ood["overall"]["answer_accuracy"],
            "system_ood_thought": system_ood["overall"]["thought_exact_accuracy"],
            "natural_ood_verified": natural_ood["overall"]["verified_rate"],
        },
        "samples": samples,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if args.save_model is not None:
        args.save_model.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": {
                    key: value.detach().cpu() for key, value in core.state_dict().items()
                },
                "config": {
                    "core_type": args.core,
                    "n_states": knowledge.n_states,
                    "n_operations": knowledge.n_operations,
                    "model_kwargs": _model_kwargs_from_args(args),
                },
                "knowledge_path": str(args.knowledge.resolve()),
                "n_parameters": n_parameters,
            },
            args.save_model,
        )
    print(f"WROTE {args.out}")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
