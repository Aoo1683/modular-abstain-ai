"""E21: verifier-free self-consistency (beam marginal / sampling majority) on bracket."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .bracket_data import load_bracket_benchmark
from .task_registry import system_from_checkpoint


def beam_with_scores(logits: torch.Tensor, width: int):
    lp = F.log_softmax(logits.float(), dim=-1)
    n, s = lp.shape
    width = max(1, min(int(width), s ** n))
    scores = torch.zeros(1)
    paths = torch.zeros((1, 0), dtype=torch.long)
    for t in range(n):
        cand = scores[:, None] + lp[t][None, :]
        vals, idx = torch.topk(cand.flatten(), k=min(width, cand.numel()))
        scores = vals
        prev = idx // s
        state = idx % s
        paths = torch.cat([paths[prev], state[:, None]], dim=1)
    return paths, scores


def _logits(system, prompt: str):
    parsed = system.knowledge.parse_color_prompt(prompt)
    starts = torch.tensor([parsed.start_state_id])
    ops = torch.tensor([parsed.operation_ids])
    lengths = torch.tensor([parsed.length])
    with torch.inference_mode():
        return parsed, system.core(starts, ops, lengths)[0, : parsed.length].cpu()


def evaluate_beam_marginal(ckpt: str, examples, widths=(4, 16, 64, 256)) -> dict[str, Any]:
    _task, system = system_from_checkpoint(ckpt)
    per_width = {w: {"n": 0, "top1_answer": 0, "marginal_answer": 0, "marginal_path_exact": 0, "selected_top1": 0} for w in widths}
    for e in examples:
        parsed, logits = _logits(system, e.prompt)
        knowledge = system.knowledge
        gold_after = tuple(knowledge.state_id(s) for s in e.state_trace[1:])
        gold_answer = knowledge.state_id(e.answer)
        for width in widths:
            paths, scores = beam_with_scores(logits, width)
            paths_list = paths.tolist()
            # probability mass by final state, then choose highest-mass final state
            mass: dict[int, float] = {}
            for path, score in zip(paths_list, scores.tolist()):
                mass[path[-1]] = mass.get(path[-1], 0.0) + torch.exp(torch.tensor(score)).item()
            chosen_final = max(mass, key=mass.get)
            best_idx = max(
                (i for i, path in enumerate(paths_list) if path[-1] == chosen_final),
                key=lambda i: float(scores[i]),
            )
            top1_path = tuple(paths_list[0])
            chosen_path = tuple(paths_list[best_idx])
            r = per_width[width]
            r["n"] += 1
            r["top1_answer"] += int(top1_path[-1] == gold_answer)
            r["marginal_answer"] += int(chosen_final == gold_answer)
            r["marginal_path_exact"] += int(chosen_path == gold_after)
            r["selected_top1"] += int(best_idx == 0)
    for w, r in per_width.items():
        r["top1_answer_accuracy"] = r["top1_answer"] / r["n"]
        r["marginal_answer_accuracy"] = r["marginal_answer"] / r["n"]
        r["marginal_path_exact_accuracy"] = r["marginal_path_exact"] / r["n"]
        r["selected_top1_rate"] = r["selected_top1"] / r["n"]
    return {"checkpoint": ckpt, "widths": list(widths), "by_width": {str(w): per_width[w] for w in widths}}


def evaluate_sampling(ckpt: str, examples, *, samples=32, temperatures=(0.5, 1.0, 1.5), seed=0) -> dict[str, Any]:
    _task, system = system_from_checkpoint(ckpt)
    gen = torch.Generator().manual_seed(seed)
    out = {str(t): {"n": 0, "majority_answer": 0} for t in temperatures}
    for e in examples:
        parsed, logits = _logits(system, e.prompt)
        gold = system.knowledge.state_id(e.answer)
        for temp in temperatures:
            probs = F.softmax(logits / temp, dim=-1)
            finals = torch.empty(samples, dtype=torch.long)
            for t in range(parsed.length):
                finals = torch.multinomial(probs[t], samples, replacement=True, generator=gen)
            counts = torch.bincount(finals, minlength=system.knowledge.n_states)
            answer = int(counts.argmax())
            out[str(temp)]["n"] += 1
            out[str(temp)]["majority_answer"] += int(answer == gold)
    for v in out.values():
        v["majority_answer_accuracy"] = v["majority_answer"] / v["n"]
    return {"checkpoint": ckpt, "samples": samples, "temperatures": list(temperatures), "by_temperature": out}


def main() -> None:
    bm = load_bracket_benchmark(style="compact")
    examples = bm.ood_eval
    checkpoints = {
        "base": [f"results/hangul_core/e12_bracket/{core}_seed{s}.pt" for core in ("gru", "rlt") for s in (0, 1, 2)],
        "wide": [f"results/hangul_core/e15_core_wide/{core}_seed{s}.pt" for core in ("gru", "rlt") for s in (0, 1)],
    }
    out: dict[str, Any] = {
        "experiment": "hangul_core_e21_verifier_free_self_consistency",
        "definition": (
            "same bracket OOD prompts and logits as E20; no verifier is called. "
            "Beam marginal groups beam candidate probabilities by final state; "
            "sampling draws independent per-step samples and takes the final-state plurality."
        ),
        "n": len(examples),
        "beam_marginal": {}, "sampling_seed0": {},
    }
    for group, ckpts in checkpoints.items():
        for ckpt in ckpts:
            ev = evaluate_beam_marginal(ckpt, examples)
            out["beam_marginal"][f"{group}:{Path(ckpt).stem}"] = {"group": group, **ev}
            print("beam", group, Path(ckpt).stem,
                  {w: round(ev["by_width"][str(w)]["marginal_answer_accuracy"], 4) for w in ev["widths"]}, flush=True)
    # Sampling self-consistency only for seed0 checkpoints (same as quick E20).
    for ckpt in checkpoints["base"][:1] + checkpoints["base"][3:4] + checkpoints["wide"][:1] + checkpoints["wide"][2:3]:
        ev = evaluate_sampling(ckpt, examples)
        out["sampling_seed0"][Path(ckpt).stem] = ev
        print("sampling", Path(ckpt).stem,
              {t: round(v["majority_answer_accuracy"], 4) for t, v in ev["by_temperature"].items()}, flush=True)
    # Compact aggregates by group.
    out["aggregate_beam_marginal"] = {}
    for group, ckpts in checkpoints.items():
        rows = [out["beam_marginal"][f"{group}:{Path(ckpt).stem}"] for ckpt in ckpts]
        out["aggregate_beam_marginal"][group] = {
            "n_checkpoints": len(rows),
            "top1_answer_accuracy": sum(r["by_width"][str(r["widths"][0])]["top1_answer_accuracy"] for r in rows) / len(rows),
            **{
                f"marginal_answer_w{w}": sum(r["by_width"][str(w)]["marginal_answer_accuracy"] for r in rows) / len(rows)
                for w in (4, 16, 64, 256)
            },
        }
    path = Path("results/hangul_core/e21_self_consistency/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path)
    print(json.dumps(out["aggregate_beam_marginal"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
