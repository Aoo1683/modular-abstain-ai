"""Optional Stage-3 analysis: RLT-lite depth 1 vs weight-tied decoder depth 2/4.

The same learned parameters are reused across decoder passes, so parameter count
is exactly equal across depths.  Training steps/batch/data/tokenizer also match;
extra depth only increases computation.  This is an optional ablation, not a
change to the selected RLT-lite core.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from .analyze_ko_pilot import _row, _stats
from .korean_pilot import build_korean_pilot_data
from .korean_task import collate_supervised
from .rlt_diagnostics import summarize_trace
from .train_ko_pilot import build_pilot_model


def _load_docs(path: Path) -> list[tuple[Path, dict[str, Any]]]:
    docs = []
    for p in sorted(path.glob("*.json")):
        if p.name.endswith(".tokenizer.json"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if "evaluation" in d and "config" in d:
            docs.append((p, d))
    return docs


def _checkpoint_for(path: Path, doc: dict[str, Any], depth: int) -> Path:
    seed = int(doc["config"]["seed"])
    if depth == 1:
        return path.parent / f"rlt_init05_seed{seed}.pt"
    return path.parent / f"rlt_d{depth}_seed{seed}.pt"


@torch.inference_mode()
def stability_trace(model, data, length: int, n_examples: int = 8) -> dict[str, Any]:
    """State-norm/cos and attention diagnostics on the first fixed examples."""
    if length <= 8:
        examples = [e for e in data.id_eval if e.length == length][:n_examples]
        encoded = [x for x in data.id_encoded if x.length == length][:n_examples]
    else:
        examples = [e for e in data.ood_eval if e.length == length][:n_examples]
        encoded = [x for x in data.ood_encoded if x.length == length][:n_examples]
    batch = collate_supervised(encoded, pad_token_id=data.tokenizer.pad_token_id)
    ids = batch.input_ids
    q = torch.full((ids.shape[0],), ids.shape[1] - 1, dtype=torch.long)
    _, _, raw = model(ids, q, return_diagnostics=True)
    summary = summarize_trace(raw)
    return {**{"n": len(examples), "length": length}, **summary["aggregate"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/rlt_depth_loop_pilot/summary.json"))
    p.add_argument("--stability", action="store_true")
    p.add_argument("--stability-examples", type=int, default=8)
    args = p.parse_args()
    base_root = Path("results/rlt_ko_pilot/color_bpe")
    depth_root = Path("results/rlt_depth_loop_pilot/color_bpe")
    sources = {
        1: _load_docs(base_root),
        2: _load_docs(depth_root),
        4: _load_docs(depth_root),
    }
    # The depth-root glob has both depth arms; partition by config.
    for depth in (2, 4):
        sources[depth] = [
            (path, d) for path, d in sources[depth]
            if int(d["config"].get("decoder_loops", 1)) == depth
        ]
    # The baseline RLT runs predate the decoder_loops CLI field.
    sources[1] = [(path, d) for path, d in sources[1] if d["config"].get("arch") == "rlt"]

    data = None
    if args.stability:
        data = build_korean_pilot_data(
            benchmark="color_rewrite", tokenizer_kind="bpe",
            train_per_length=48, eval_per_answer=16, bpe_vocab_size=500,
        )

    result: dict[str, Any] = {"protocol": {}, "depths": {}}
    all_rows: list[dict[str, Any]] = []
    key_metrics = [
        "n_parameters", "id_tf_answer_accuracy", "id_tf_token_accuracy",
        "id_tf_thought_exact_accuracy", "id_free_answer_accuracy",
        "id_free_full_accuracy", "ood_tf_token_accuracy", "ood_tf_answer_accuracy",
        "ood_free_format_rate", "ood_free_answer_accuracy", "ood_free_full_accuracy",
        "time_train_s",
    ]
    for depth in (1, 2, 4):
        entries = sources[depth]
        docs = [d for _, d in entries]
        rows = sorted((_row(d) for d in docs), key=lambda r: r["seed"])
        if not rows:
            result["depths"][str(depth)] = {"n": 0}
            continue
        aggregate = {key: _stats(row[key] for row in rows) for key in rows[0] if key != "seed"}
        by_length = {"id": {}, "ood": {}}
        for split in ("id", "ood"):
            lengths = sorted(
                {
                    length
                    for d in docs
                    for length in d["evaluation"]["teacher_forced"][split]["by_length"]
                },
                key=int,
            )
            for length in lengths:
                item: dict[str, Any] = {"length": int(length)}
                for source in ("teacher_forced", "free_generation"):
                    table = docs[0]["evaluation"][source][split]
                    if table is None:
                        continue
                    for metric in (
                        "answer_accuracy", "full_accuracy", "token_accuracy",
                        "thought_exact_accuracy",
                    ):
                        vals = []
                        for d in docs:
                            t = d["evaluation"][source][split]
                            if not t or length not in t["by_length"]:
                                continue
                            v = t["by_length"][length].get(metric)
                            if isinstance(v, (int, float)):
                                vals.append(float(v))
                        if vals:
                            item[f"{source}_{metric}"] = _stats(vals)
                by_length[split][length] = item
        stability: dict[str, Any] = {}
        if args.stability and data is not None:
            for path, d in entries:
                seed = int(d["config"]["seed"])
                ckpt = _checkpoint_for(path, d, depth)
                config = dict(d["config"])
                config["decoder_loops"] = depth
                model = build_pilot_model(
                    SimpleNamespace(**config),
                    data.tokenizer.vocab_size,
                    data.tokenizer.pad_token_id,
                )
                loaded = torch.load(ckpt, map_location="cpu", weights_only=False)
                model.load_state_dict(loaded["state_dict"], strict=True)
                model.eval()
                traces = {}
                for length in (8, 16):
                    traces[str(length)] = stability_trace(
                        model, data, length, args.stability_examples
                    )
                stability[str(seed)] = {
                    "checkpoint": str(ckpt),
                    "traces": traces,
                    "state_l2_last_L16": traces["16"]["state_l2_last"],
                    "state_l2_last_over_first_L16": traces["16"]["state_l2_last_over_first"],
                    "state_cos_mean_L16": traces["16"]["state_cos_mean"],
                    "attn_entropy_norm_mean_L16": traces["16"]["attn_entropy_norm_mean"],
                    "all_finite": bool(all(
                        torch.isfinite(torch.tensor(v)).item()
                        for v in traces["16"].values()
                        if isinstance(v, (int, float))
                    )),
                }
        result["depths"][str(depth)] = {
            "n": len(rows),
            "seeds": [r["seed"] for r in rows],
            "n_parameters": rows[0]["n_parameters"],
            "aggregate": aggregate,
            "by_length": by_length,
            "by_seed": rows,
            "stability": stability,
        }
        for row in rows:
            all_rows.append({"decoder_loops": depth, **row})

    result["protocol"] = {
        "task": "color_rewrite, compact BPE, init_scale=0.5",
        "depths": [1, 2, 4],
        "weight_tied": True,
        "seeds": [0, 1, 2],
        "steps": 1500,
        "batch_size": 64,
        "note": (
            "Same parameters exactly (all depths reuse the same decoder block); "
            "depth>1 increases compute per token, so this is not compute-matched. "
            "Depth 1 is the already-reported RLT-lite init05 pilot; depth 2/4 were "
            "run afterwards as the optional Stage-3 ablation."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {args.out}")
    for depth in (1, 2, 4):
        v = result["depths"][str(depth)]
        if not v.get("n"):
            continue
        a = v["aggregate"]
        print(
            "depth", depth, "n", v["n"], "params", v["n_parameters"],
            "ID_free_full", round(a["id_free_full_accuracy"]["mean"], 4),
            "ID_tf_thought", round(a["id_tf_thought_exact_accuracy"]["mean"], 4),
            "OOD_tf_token", round(a["ood_tf_token_accuracy"]["mean"], 4),
            "OOD_free_full", round(a["ood_free_full_accuracy"]["mean"], 4),
            "OOD_free_answer", round(a["ood_free_answer_accuracy"]["mean"], 4),
            "train_s", round(a["time_train_s"]["mean"], 1),
        )
        if v.get("stability"):
            for seed, st in v["stability"].items():
                print(
                    "  seed", seed, "L16 norm last", round(st["state_l2_last_L16"], 3),
                    "ratio", round(st["state_l2_last_over_first_L16"], 3),
                    "cos", round(st["state_cos_mean_L16"], 3),
                    "finite", st["all_finite"],
                )


if __name__ == "__main__":
    main()
