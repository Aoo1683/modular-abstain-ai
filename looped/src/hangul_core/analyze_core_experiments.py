"""Aggregate HANGUL-CORE E1 modular state-thinker experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable


def _stats(values: Iterable[float]) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    return {
        "n": len(vals),
        "mean": float(mean(vals)),
        "sd": float(stdev(vals)) if len(vals) > 1 else None,
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def _extract(doc: dict[str, Any]) -> dict[str, Any]:
    ev = doc["evaluation"]
    c = doc["config"]
    id_s = ev["end_to_end_compact"]["id"]["overall"]
    od_s = ev["end_to_end_compact"]["ood"]["overall"]
    id_c = ev["core"]["id"]["overall"]
    od_c = ev["core"]["ood"]["overall"]
    return {
        "seed": int(c["seed"]),
        "core": c["core"],
        "n_parameters": int(doc["n_parameters"]),
        "steps": int(c["steps"]),
        "batch_size": int(c["batch_size"]),
        "train_source": c["train_source"],
        "train_per_length": int(c.get("train_per_length", 0)),
        "lr": float(c["lr"]),
        "id_answer": id_s["answer_accuracy"],
        "id_thought_exact": id_s["thought_exact_accuracy"],
        "id_verified": id_s["verified_rate"],
        "id_state_token": id_s["state_token_accuracy"],
        "ood_answer": od_s["answer_accuracy"],
        "ood_thought_exact": od_s["thought_exact_accuracy"],
        "ood_verified": od_s["verified_rate"],
        "ood_state_token": od_s["state_token_accuracy"],
        "ood_core_answer": od_c["answer_accuracy"],
        "ood_core_thought": od_c["thought_exact_accuracy"],
        "id_core_answer": id_c["answer_accuracy"],
        "natural_id_verified": ev["end_to_end_natural"]["id"]["overall"]["verified_rate"],
        "natural_ood_verified": ev["end_to_end_natural"]["ood"]["overall"]["verified_rate"],
        "train_s": doc["timing"]["train_s"],
        "total_s": doc["timing"]["total_s"],
    }


def _by_length_cross_seed(docs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for split in ("id", "ood"):
        lengths = sorted(
            {length for d in docs for length in d["evaluation"]["end_to_end_compact"][split]["by_length"]},
            key=int,
        )
        out[split] = {}
        for length in lengths:
            items = [
                d["evaluation"]["end_to_end_compact"][split]["by_length"][length]
                for d in docs
            ]
            out[split][length] = {
                "n_per_length_per_seed": items[0]["n"],
                "answer_accuracy": _stats(i["answer_accuracy"] for i in items),
                "thought_exact_accuracy": _stats(i["thought_exact_accuracy"] for i in items),
                "state_token_accuracy": _stats(i["state_token_accuracy"] for i in items),
                "verified_rate": _stats(i["verified_rate"] for i in items),
            }
    return out


def _summarize_group(folder: Path) -> dict[str, Any]:
    docs = []
    for p in sorted(folder.glob("*.json")):
        if p.name.endswith(".tokenizer.json"):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if (
            isinstance(d, dict)
            and "evaluation" in d
            and "config" in d
            and "end_to_end_compact" in d["evaluation"]
        ):
            docs.append(d)
    group: dict[str, Any] = {}
    for core in ("gru", "rlt"):
        cd = [d for d in docs if d["config"].get("core") == core]
        if not cd:
            continue
        rows = sorted((_extract(d) for d in cd), key=lambda r: r["seed"])
        numeric = [
            k for k in rows[0]
            if k not in ("seed", "core", "train_source", "train_per_length")
        ]
        agg = {k: _stats(r[k] for r in rows) for k in numeric}
        group[core] = {
            "n": len(cd),
            "seeds": [r["seed"] for r in rows],
            "by_seed": rows,
            "aggregate": agg,
            "by_length": _by_length_cross_seed(cd),
            "config": {
                k: cd[0]["config"].get(k)
                for k in (
                    "core", "steps", "batch_size", "lr", "train_source",
                    "train_per_length", "train_min", "train_max", "d_model",
                    "hidden_size", "n_heads", "d_ff", "max_pos", "init_scale",
                    "eval_per_answer",
                )
            },
        }
    return group


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/hangul_core"))
    args = parser.parse_args()
    result: dict[str, Any] = {"groups": {}}
    for name in (
        "e1_modular", "e1b_matched", "e2_box_modular", "e2b_box_matched",
        "e3_supervision", "e7_branch", "e9_number", "e9_number_long6000",
        "e12_bracket", "e12_bracket_long6000",
        "e15_core_wide",
    ):
        folder = args.root / name
        if folder.exists():
            group = _summarize_group(folder)
            if group:
                result["groups"][name] = group
    # Keep explicit reference to the prior end-to-end Korean pilot; its results
    # are not rerun here and are not mixed into the new modular group means.
    old_path = Path("results/rlt_ko_pilot/summary.json")
    if old_path.exists():
        old = json.loads(old_path.read_text(encoding="utf-8"))
        result["prior_end_to_end_reference"] = {
            "source": str(old_path),
            "rlt_init05": {
                "id_free_full": old["architectures"]["rlt_init05"]["aggregate"]["id_free_full_accuracy"],
                "ood_free_full": old["architectures"]["rlt_init05"]["aggregate"]["ood_free_full_accuracy"],
                "ood_tf_token": old["architectures"]["rlt_init05"]["aggregate"]["ood_tf_token_accuracy"],
            },
            "ffn_d2ff176": {
                "id_free_full": old["architectures"]["ffn_d2ff176"]["aggregate"]["id_free_full_accuracy"],
                "ood_free_full": old["architectures"]["ffn_d2ff176"]["aggregate"]["ood_free_full_accuracy"],
                "ood_tf_token": old["architectures"]["ffn_d2ff176"]["aggregate"]["ood_tf_token_accuracy"],
            },
        }
    out = args.root / "summary.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {out}")
    for gname, group in result["groups"].items():
        for core, info in group.items():
            a = info["aggregate"]
            print(
                gname, core, "n", info["n"],
                "params", int(a["n_parameters"]["mean"]),
                "ID_answer", round(a["id_answer"]["mean"], 4),
                "ID_verified", round(a["id_verified"]["mean"], 4),
                "OOD_answer", round(a["ood_answer"]["mean"], 4),
                "OOD_thought", round(a["ood_thought_exact"]["mean"], 4),
                "OOD_verified", round(a["ood_verified"]["mean"], 4),
                "OOD_state_tok", round(a["ood_state_token"]["mean"], 4),
            )


if __name__ == "__main__":
    main()
