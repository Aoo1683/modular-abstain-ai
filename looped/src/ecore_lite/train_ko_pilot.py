"""Train the small Korean "think in Korean, answer in Korean" RLT-lite pilot.

The model is trained as a causal next-token predictor on compact Korean
instructions and completion-only targets.  RLT-lite is compared with a
parameter-matched unrolled Transformer (FFN) baseline under the same data,
optimizer, step budget, batch size and decoding procedure.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Optional, Sequence

import torch
import torch.nn.functional as F

from .korean_pilot import KoreanPilotData, build_korean_pilot_data
from .korean_task import (
    ANSWER_CLOSE,
    ANSWER_OPEN,
    SupervisedEncoding,
    collate_supervised,
    verify_completion,
)
from .korean_tokenization import KoreanTokenizerBase
from .models import RLTLite, UnrolledTransformer, count_parameters
from .train_permutation import lr_at, set_seed


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["rlt", "ffn"], required=True)
    p.add_argument(
        "--benchmark", choices=["color_rewrite", "box_move"], default="color_rewrite"
    )
    p.add_argument("--tokenizer", choices=["bpe", "syllable", "jamo"], default="bpe")
    p.add_argument("--prompt-style", choices=["compact", "natural"], default="compact")
    p.add_argument("--bpe-vocab-size", type=int, default=500)
    p.add_argument("--data-seed", type=int, default=20261226)
    p.add_argument("--train-per-length", type=int, default=48)
    p.add_argument("--eval-per-answer", type=int, default=16)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=128)
    p.add_argument("--max-pos", type=int, default=160)
    p.add_argument(
        "--ffn-depth",
        type=int,
        default=2,
        help="depth of the unrolled FFN baseline (unused for --arch rlt)",
    )
    # RLT-lite stabilization knobs chosen from the S5 Phase-1 audit.
    p.add_argument("--init-scale", type=float, default=1.0)
    p.add_argument("--gate-bias-init", type=float, default=0.0)
    p.add_argument("--state-norm-mode", choices=["none", "carry"], default="none")
    p.add_argument(
        "--decoder-loops",
        type=int,
        default=1,
        help="optional weight-tied repeated decoder passes per token (RLT only)",
    )
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--gen-examples-per-length", type=int, default=12)
    p.add_argument("--gen-batch-size", type=int, default=16)
    p.add_argument("--skip-generation", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save-model", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    return p


def build_pilot_model(args, vocab_size: int, pad_token_id: int):
    if args.arch == "rlt":
        model = RLTLite(
            vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            d_ff=args.d_ff,
            max_pos=args.max_pos,
            gate_bias_init=args.gate_bias_init,
            init_scale=args.init_scale,
            state_norm_mode=args.state_norm_mode,
            out_dim=vocab_size,
            decoder_loops=int(getattr(args, "decoder_loops", 1)),
        )
    else:
        model = UnrolledTransformer(
            vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            d_ff=args.d_ff,
            depth=args.ffn_depth,
            max_pos=args.max_pos,
            out_dim=vocab_size,
        )
    # The model constructors keep the legacy padding id at vocab_size - 1.
    # Re-point the embedding to the shared pilot tokenizer's id 0.
    model.tok_emb.padding_idx = int(pad_token_id)
    with torch.no_grad():
        model.tok_emb.weight[int(pad_token_id)].zero_()
    return model


def _batch_to_device(batch, device):
    return {
        "input_ids": batch.input_ids.to(device),
        "labels": batch.labels.to(device),
        "loss_mask": batch.loss_mask.to(device),
        "lengths": batch.lengths.to(device),
        "prompt_lengths": batch.prompt_lengths.to(device),
    }


def sequence_logits(model, input_ids: torch.Tensor) -> torch.Tensor:
    """[B, T, V] causal logits; position t predicts token t+1."""
    b, t = input_ids.shape
    query_pos = torch.full((b,), t - 1, dtype=torch.long, device=input_ids.device)
    _, _, logits = model(
        input_ids, query_pos, return_sequence_logits=True
    )
    return logits


def _answer_token_indices(
    tokenizer: KoreanTokenizerBase, completion: str
) -> list[int]:
    start = completion.rindex(ANSWER_OPEN) + len(ANSWER_OPEN)
    end = completion.rindex(ANSWER_CLOSE)
    tokenized = tokenizer.encode_with_offsets(completion)
    return [
        index
        for index, (left, right) in enumerate(tokenized.offsets)
        if left >= start and right <= end and right > left
    ]


def _aggregate_tf_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def summarize(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0}
        total_tokens = sum(r["completion_tokens"] for r in subset)
        correct_tokens = sum(r["correct_completion_tokens"] for r in subset)
        return {
            "n": len(subset),
            "token_accuracy": correct_tokens / total_tokens if total_tokens else None,
            "completion_exact_accuracy": mean(
                float(r["completion_exact"]) for r in subset
            ),
            "answer_token_exact_accuracy": mean(
                float(r["answer_tokens_ok"]) for r in subset
            ),
            "answer_accuracy": mean(float(r["answer_ok"]) for r in subset),
            "format_rate": mean(float(r["format_ok"]) for r in subset),
            "thought_exact_accuracy": mean(float(r["thought_ok"]) for r in subset),
            "full_completion_exact_accuracy": mean(float(r["full_ok"]) for r in subset),
        }

    by_length: dict[str, Any] = {}
    for length in sorted({int(row["length"]) for row in rows}):
        by_length[str(length)] = summarize([r for r in rows if int(r["length"]) == length])
    return {"overall": summarize(rows), "by_length": by_length}


@torch.inference_mode()
def evaluate_teacher_forced(
    model,
    examples: Sequence[Any],
    encoded: Sequence[SupervisedEncoding],
    tokenizer: KoreanTokenizerBase,
    *,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
    keep_rows: bool = False,
) -> dict[str, Any]:
    """Score completion-only predictions with gold previous tokens.

    Teacher forcing means every completion token is predicted from the gold
    prior completion prefix, so this is not evidence of free-running thought.
    ``answer_accuracy`` requires the predicted completion to have the exact
    two-tag envelope and the gold answer; ``answer_token_exact_accuracy`` only
    checks the answer-content tokens.  Free-running accuracy is measured
    separately by :func:`evaluate_free_generation`.
    """

    was_training = model.training
    model.eval()
    rows: list[dict[str, Any]] = []
    try:
        for start in range(0, len(examples), batch_size):
            stop = min(start + batch_size, len(examples))
            chunk_examples = examples[start:stop]
            chunk_enc = encoded[start:stop]
            batch = collate_supervised(
                chunk_enc, pad_token_id=tokenizer.pad_token_id
            )
            ids = batch.input_ids.to(device)
            masks = batch.loss_mask.to(device)
            logits_seq = sequence_logits(model, ids)
            if logits_seq.shape[:2] != ids.shape:
                raise RuntimeError("sequence logits did not preserve [B,T]")
            pred = logits_seq[:, :-1].argmax(dim=-1).detach().cpu()
            targets = ids[:, 1:].detach().cpu()
            shifted_mask = masks[:, 1:].detach().cpu()
            for row, (example, enc) in enumerate(zip(chunk_examples, chunk_enc)):
                mask = shifted_mask[row]
                pred_ids = pred[row][mask]
                gold_ids = targets[row][mask]
                if pred_ids.numel() != len(enc.completion_ids):
                    raise RuntimeError(
                        f"loss-mask/target mismatch for {enc.example_id}: "
                        f"{pred_ids.numel()} != {len(enc.completion_ids)}"
                    )
                tokenized = tokenizer.encode_with_offsets(example.completion)
                if tuple(tokenized.ids) != tuple(enc.completion_ids[:-1]):
                    raise RuntimeError(
                        f"completion tokenization mismatch for {enc.example_id}"
                    )
                text = tokenizer.decode(
                    [int(t) for t in pred_ids.tolist()], skip_special_tokens=True
                )
                verification = verify_completion(example, text)
                answer_indices = _answer_token_indices(tokenizer, example.completion)
                answer_ok_tokens = bool(answer_indices) and all(
                    int(pred_ids[i]) == int(tokenized.ids[i]) for i in answer_indices
                )
                rows.append(
                    {
                        "id": example.id,
                        "length": example.length,
                        "completion_tokens": int(pred_ids.numel()),
                        "correct_completion_tokens": int(
                            (pred_ids == gold_ids).sum().item()
                        ),
                        "completion_exact": bool(
                            torch.equal(pred_ids, torch.tensor(enc.completion_ids))
                        ),
                        "answer_tokens_ok": bool(answer_ok_tokens),
                        "format_ok": verification.format_ok,
                        "thought_ok": verification.thought_ok,
                        "answer_ok": verification.answer_ok,
                        "full_ok": verification.ok,
                        "prediction_text": text if keep_rows else None,
                    }
                )
    finally:
        model.train(was_training)
    result = _aggregate_tf_rows(rows)
    if keep_rows:
        result["rows"] = rows
    return result


@torch.inference_mode()
def generate_greedy(
    model,
    prompt_ids: Sequence[Sequence[int]],
    tokenizer: KoreanTokenizerBase,
    *,
    max_new_tokens: int,
    batch_size: int = 16,
    device: str | torch.device = "cpu",
) -> list[list[int]]:
    """Greedy decoding with a right-padded batch and per-row active lengths."""
    was_training = model.training
    model.eval()
    pad = tokenizer.pad_token_id
    eos = tokenizer.eos_token_id
    outputs: list[list[int]] = []
    try:
        for start in range(0, len(prompt_ids), batch_size):
            chunk = list(prompt_ids[start : start + batch_size])
            b = len(chunk)
            max_prompt = max(len(row) for row in chunk)
            ids = torch.full(
                (b, max_prompt + max_new_tokens), pad, dtype=torch.long, device=device
            )
            lengths = torch.empty(b, dtype=torch.long, device=device)
            for row, prompt in enumerate(chunk):
                ids[row, : len(prompt)] = torch.tensor(prompt, dtype=torch.long, device=device)
                lengths[row] = len(prompt)
            finished = torch.zeros(b, dtype=torch.bool, device=device)
            rows = torch.arange(b, device=device)
            for _ in range(max_new_tokens):
                if bool(finished.all()):
                    break
                q = lengths - 1
                _, _, seq = model(ids, q, return_sequence_logits=True)
                next_token = seq[rows, q].argmax(dim=-1)
                active = ~finished
                if not bool(active.any()):
                    break
                safe_rows = rows[active]
                ids[safe_rows, lengths[safe_rows]] = next_token[active]
                lengths[safe_rows] += 1
                finished[safe_rows] = next_token[active].eq(eos)
            for row in range(b):
                prompt_len = len(chunk[row])
                outputs.append(ids[row, prompt_len : int(lengths[row])].tolist())
    finally:
        model.train(was_training)
    return outputs


@torch.inference_mode()
def evaluate_free_generation(
    model,
    examples: Sequence[Any],
    encoded: Sequence[SupervisedEncoding],
    tokenizer: KoreanTokenizerBase,
    *,
    examples_per_length: int,
    batch_size: int = 16,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Greedy-generate the full Korean thought+answer and verify it."""

    was_training = model.training
    model.eval()
    rows: list[dict[str, Any]] = []
    try:
        for length in sorted({int(e.length) for e in examples}):
            indices = [i for i, e in enumerate(examples) if int(e.length) == length]
            indices = indices[:examples_per_length]
            if not indices:
                continue
            prompts = [encoded[i].prompt_ids for i in indices]
            max_new = max(len(encoded[i].completion_ids) for i in indices) + 2
            # Cap generation by max_pos at callers; here the caller has checked
            # the data's max total length and budget.
            generated = generate_greedy(
                model,
                prompts,
                tokenizer,
                max_new_tokens=max_new,
                batch_size=batch_size,
                device=device,
            )
            for i, gen_ids in zip(indices, generated):
                example = examples[i]
                text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                verification = verify_completion(example, text)
                rows.append(
                    {
                        "id": example.id,
                        "length": int(length),
                        "n_generated_tokens": len(gen_ids),
                        "format_ok": verification.format_ok,
                        "thought_ok": verification.thought_ok,
                        "answer_ok": verification.answer_ok,
                        "full_ok": verification.ok,
                        "parsed_answer": verification.parsed_answer,
                        "generated_text": text,
                    }
                )
    finally:
        model.train(was_training)
    by_length = {}
    for length in sorted({r["length"] for r in rows}):
        subset = [r for r in rows if r["length"] == length]
        by_length[str(length)] = {
            "n": len(subset),
            "format_rate": mean(float(r["format_ok"]) for r in subset),
            "answer_accuracy": mean(float(r["answer_ok"]) for r in subset),
            "thought_exact_accuracy": mean(float(r["thought_ok"]) for r in subset),
            "full_accuracy": mean(float(r["full_ok"]) for r in subset),
        }
    overall = {
        "n": len(rows),
        "format_rate": mean(float(r["format_ok"]) for r in rows) if rows else None,
        "answer_accuracy": mean(float(r["answer_ok"]) for r in rows) if rows else None,
        "thought_exact_accuracy": mean(float(r["thought_ok"]) for r in rows) if rows else None,
        "full_accuracy": mean(float(r["full_ok"]) for r in rows) if rows else None,
    }
    return {"overall": overall, "by_length": by_length, "rows": rows}


def _mean_metric(result: dict[str, Any], key: str) -> Optional[float]:
    return result.get("overall", {}).get(key)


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

    t0 = time.perf_counter()
    data: KoreanPilotData = build_korean_pilot_data(
        benchmark=args.benchmark,
        tokenizer_kind=args.tokenizer,
        data_seed=args.data_seed,
        train_per_length=args.train_per_length,
        eval_per_answer=args.eval_per_answer,
        bpe_vocab_size=args.bpe_vocab_size,
        prompt_style=args.prompt_style,
        include_eos=True,
    )
    vocab_size = data.tokenizer.vocab_size
    max_data_len = max(
        data.stats["splits"]["train"]["total_tokens_max"],
        data.stats["splits"]["id_eval"]["total_tokens_max"],
        data.stats["splits"]["ood_eval"]["total_tokens_max"],
    )
    if max_data_len > args.max_pos:
        raise SystemExit(
            f"max_pos={args.max_pos} is smaller than max tokenized length {max_data_len}"
        )
    if not args.skip_generation and args.gen_examples_per_length > 0:
        if max_data_len + 2 > args.max_pos:
            raise SystemExit("max_pos leaves no room for two extra generation tokens")
    set_seed(args.seed)
    torch.manual_seed(args.seed)
    model = build_pilot_model(args, vocab_size, data.tokenizer.pad_token_id).to(device)
    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    train_generator = torch.Generator().manual_seed(7000 + args.seed)
    history: list[dict[str, Any]] = []
    probes: list[dict[str, Any]] = []
    timing = {"train_s": 0.0, "eval_s": 0.0, "generation_s": 0.0, "total_s": 0.0}
    t_train = 0.0

    def run_teacher_forced_probe(step: int) -> None:
        nonlocal t_train
        started = time.perf_counter()
        id_tf = evaluate_teacher_forced(
            model,
            data.id_eval,
            data.id_encoded,
            data.tokenizer,
            batch_size=args.eval_batch_size,
            device=device,
        )
        ood_tf = evaluate_teacher_forced(
            model,
            data.ood_eval,
            data.ood_encoded,
            data.tokenizer,
            batch_size=args.eval_batch_size,
            device=device,
        )
        timing["eval_s"] += time.perf_counter() - started
        probes.append(
            {
                "step": int(step),
                "id_teacher_forced": id_tf,
                "ood_teacher_forced": ood_tf,
            }
        )
        print(
            f"[ko-probe {args.arch} seed={args.seed} step={step}] "
            f"ID_ans_tf {_mean_metric(id_tf, 'answer_accuracy'):.3f} "
            f"OOD_ans_tf {_mean_metric(ood_tf, 'answer_accuracy'):.3f}",
            flush=True,
        )

    for step in range(args.steps):
        step_started = time.perf_counter()
        cur_lr = lr_at(step, args.steps, args.lr, args.warmup_frac)
        for group in optimizer.param_groups:
            group["lr"] = cur_lr
        indices = torch.randint(
            0,
            len(data.train_encoded),
            (args.batch_size,),
            generator=train_generator,
        ).tolist()
        batch = collate_supervised(
            [data.train_encoded[i] for i in indices],
            pad_token_id=data.tokenizer.pad_token_id,
        )
        ids = batch.input_ids.to(device)
        loss_mask = batch.loss_mask.to(device)
        outputs = sequence_logits(model, ids)
        logits = outputs[:, :-1].reshape(-1, vocab_size)
        target = ids[:, 1:].reshape(-1)
        shifted_mask = loss_mask[:, 1:].reshape(-1)
        if not bool(shifted_mask.any()):
            raise RuntimeError("batch has no supervised completion tokens")
        loss = F.cross_entropy(logits[shifted_mask], target[shifted_mask])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_clip_return = torch.nn.utils.clip_grad_norm_(
            model.parameters(), args.grad_clip
        )
        optimizer.step()
        timing["train_s"] += time.perf_counter() - step_started
        if (step + 1) % args.log_every == 0 or step == args.steps - 1:
            with torch.inference_mode():
                train_tok_acc = (
                    (outputs[:, :-1][loss_mask[:, 1:]].argmax(-1)
                     == ids[:, 1:][loss_mask[:, 1:]]).float().mean().item()
                )
            rec = {
                "step": step + 1,
                "loss": float(loss.detach()),
                "lr": cur_lr,
                "train_completion_token_accuracy": float(train_tok_acc),
                "grad_norm_before_clip": float(grad_clip_return),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            history.append(rec)
            print(
                f"[ko-train {args.arch} seed={args.seed}] step {step + 1}/{args.steps} "
                f"loss {rec['loss']:.4f} token_acc {train_tok_acc:.3f} "
                f"grad {rec['grad_norm_before_clip']:.2f} elapsed {rec['elapsed_s']}s",
                flush=True,
            )
        if args.eval_every > 0 and (step + 1) % args.eval_every == 0:
            run_teacher_forced_probe(step + 1)

    # Final held-out scores.
    eval_started = time.perf_counter()
    final_id_tf = evaluate_teacher_forced(
        model,
        data.id_eval,
        data.id_encoded,
        data.tokenizer,
        batch_size=args.eval_batch_size,
        device=device,
    )
    final_ood_tf = evaluate_teacher_forced(
        model,
        data.ood_eval,
        data.ood_encoded,
        data.tokenizer,
        batch_size=args.eval_batch_size,
        device=device,
    )
    timing["eval_s"] += time.perf_counter() - eval_started
    if args.skip_generation or args.gen_examples_per_length <= 0:
        id_gen = None
        ood_gen = None
    else:
        gen_started = time.perf_counter()
        id_gen = evaluate_free_generation(
            model,
            data.id_eval,
            data.id_encoded,
            data.tokenizer,
            examples_per_length=args.gen_examples_per_length,
            batch_size=args.gen_batch_size,
            device=device,
        )
        ood_gen = evaluate_free_generation(
            model,
            data.ood_eval,
            data.ood_encoded,
            data.tokenizer,
            examples_per_length=args.gen_examples_per_length,
            batch_size=args.gen_batch_size,
            device=device,
        )
        timing["generation_s"] += time.perf_counter() - gen_started
    timing["total_s"] = time.perf_counter() - t0

    # Small qualitative sample, including one ID and one OOD generation if run.
    gen_samples: list[dict[str, Any]] = []
    if id_gen is not None and id_gen["rows"]:
        for row in id_gen["rows"][:2]:
            gen_samples.append({"split": "id", **row})
    if ood_gen is not None and ood_gen["rows"]:
        for row in ood_gen["rows"][:2]:
            gen_samples.append({"split": "ood", **row})

    result = {
        "experiment": "korean_rlt_lite_pilot_v1",
        "config": {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in vars(args).items()
            if k not in ("out", "overwrite", "save_model")
        },
        "n_parameters": n_params,
        "vocab_size": vocab_size,
        "pad_token_id": data.tokenizer.pad_token_id,
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
        ),
        "torch_version": torch.__version__,
        "tokenizer": data.tokenizer.vocab_info(),
        "data": data.stats,
        "timing": {k: round(v, 3) for k, v in timing.items()},
        "history": history,
        "teacher_forced_probes": probes,
        "evaluation": {
            "teacher_forced": {"id": final_id_tf, "ood": final_ood_tf},
            "free_generation": {"id": id_gen, "ood": ood_gen},
            "final_id_answer_accuracy_tf": _mean_metric(final_id_tf, "answer_accuracy"),
            "final_ood_answer_accuracy_tf": _mean_metric(final_ood_tf, "answer_accuracy"),
            "final_id_free_answer_accuracy": (
                _mean_metric(id_gen, "answer_accuracy") if id_gen else None
            ),
            "final_ood_free_answer_accuracy": (
                _mean_metric(ood_gen, "answer_accuracy") if ood_gen else None
            ),
            "final_id_free_full_accuracy": (
                _mean_metric(id_gen, "full_accuracy") if id_gen else None
            ),
            "final_ood_free_full_accuracy": (
                _mean_metric(ood_gen, "full_accuracy") if ood_gen else None
            ),
        },
        "generation_samples": gen_samples,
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
                    key: value.detach().cpu() for key, value in model.state_dict().items()
                },
                "config": result["config"],
                "tokenizer_kind": args.tokenizer,
                "vocab_size": vocab_size,
                "tokenizer_special_ids": {
                    "pad": data.tokenizer.pad_token_id,
                    "unk": data.tokenizer.unk_token_id,
                    "bos": data.tokenizer.bos_token_id,
                    "eos": data.tokenizer.eos_token_id,
                },
            },
            args.save_model,
        )
        if args.tokenizer == "bpe":
            backend = data.tokenizer.backend  # type: ignore[attr-defined]
            args.save_model.with_suffix(".tokenizer.json").write_text(
                backend.to_str(), encoding="utf-8"
            )
    print(f"WROTE {args.out}")
    print(
        json.dumps(
            {
                "n_parameters": n_params,
                "vocab_size": vocab_size,
                "timing": result["timing"],
                "evaluation": {
                    k: v
                    for k, v in result["evaluation"].items()
                    if k.startswith("final_")
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
