"""E79: pre-scale decision — mid-size speed/memory benchmark + seed-stability gate."""
from __future__ import annotations

import gc
import json
import statistics
import time
from pathlib import Path

import torch

from .cores import GRUStateCore, RLTStateCore, count_parameters
from .permutation_induction import InContextPermutationCore


def _to_device(t, device):
    return t.to(device) if isinstance(t, torch.Tensor) else t


def _specs():
    return {
        "gru_small": ("gru", 64, False),
        "gru_medium": ("gru", 128, False),
        "rlt_small": ("rlt", 64, False),
        "rlt_medium": ("rlt", 128, False),
        "attn_small": ("attn", 64, False),
        "attn_medium": ("attn", 128, False),
    }


def _make_model(kind: str, width: int):
    if kind == "gru":
        return GRUStateCore(25, 2, d_model=width, hidden_size=2 * width, num_layers=1, dropout=0.0)
    if kind == "rlt":
        return RLTStateCore(25, 2, d_model=width, n_heads=4, d_ff=2 * width,
                            max_pos=32, init_scale=0.5)
    return InContextPermutationCore(n_states=7, d_model=width, n_heads=4,
                                    d_ff=2 * width, n_layers=2, max_pos=32, dropout=0.0)


def _make_inputs(kind: str, device, batch: int = 256, length: int = 16):
    if kind == "attn":
        return (torch.randint(0, 21, (batch, length), device=device),)
    return (
        torch.randint(0, 25, (batch,), device=device),
        torch.randint(0, 2, (batch, length), device=device),
    )


def _train_step(model, inputs, optimizer):
    optimizer.zero_grad(set_to_none=True)
    out = model(*inputs)
    loss = out.float().pow(2).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()


def _benchmark(name: str, kind: str, width: int, device, batch=256, length=16,
               warmup=3, timed=15):
    torch.manual_seed(79)
    model = _make_model(kind, width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    inputs = tuple(_to_device(x, device) for x in _make_inputs(kind, device, batch, length))
    model.train()
    for _ in range(warmup):
        _train_step(model, inputs, optimizer)
    torch.cuda.synchronize(device) if device.type == "cuda" else None
    # Memory of one training step after warmup (optimizer states allocated).
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        base_mem = torch.cuda.memory_allocated(device)
        _train_step(model, inputs, optimizer)
        torch.cuda.synchronize(device)
        peak_mem = torch.cuda.max_memory_allocated(device)
        reserved_peak = torch.cuda.max_memory_reserved(device)
    else:
        base_mem = peak_mem = reserved_peak = None
    times = []
    for _ in range(timed):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        _train_step(model, inputs, optimizer)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    p = count_parameters(model)
    rec = {
        "name": name, "kind": kind, "width": width,
        "n_parameters": int(p),
        "param_mb_fp32": p * 4 / 1e6,
        "step_ms_median": statistics.median(times),
        "step_ms_mean": statistics.mean(times),
        "step_ms_min": min(times), "step_ms_p95": sorted(times)[int(0.95 * (len(times) - 1))],
        "step_ms_max": max(times),
        "batch": batch, "seq_len_tokens": length,
        "peak_allocated_mb": peak_mem / 1e6 if peak_mem is not None else None,
        "base_allocated_mb": base_mem / 1e6 if base_mem is not None else None,
        "step_peak_delta_mb": (peak_mem - base_mem) / 1e6 if peak_mem is not None and base_mem is not None else None,
        "peak_reserved_mb": reserved_peak / 1e6 if reserved_peak is not None else None,
    }
    del model, optimizer, inputs
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {
        "experiment": "hangul_core_e79_prescale_core_decision",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "benchmark": {},
        "seed_evidence": {},
    }
    for name, (kind, width, _) in _specs().items():
        rec = _benchmark(name, kind, width, device)
        out["benchmark"][name] = rec
        print(name, rec["n_parameters"], round(rec["step_ms_median"], 2),
              round(rec["step_peak_delta_mb"] or 0, 1), flush=True)

    stable = json.loads(Path("results/rlt_stabilize/analysis/summary.json").read_text(encoding="utf-8"))
    base = stable["baseline"]["rerun"]
    init05 = stable["interventions"]["init05"]
    out["seed_evidence"]["rlt_w128_permutation_10seed"] = {
        "baseline_init1.0": {k: base.get(k) for k in ("success_count_ood_gt_90", "ood", "success_wilson_95ci")},
        "init_scale0.5": {k: init05.get(k) for k in ("success_count_ood_gt_90", "ood", "success_rate", "wilson_95ci")},
    }
    wide = {}
    for kind in ("gru", "rlt"):
        vals = []
        params = []
        for seed in (0, 1):
            d = json.loads(Path(f"results/hangul_core/e15_core_wide/{kind}_seed{seed}.json").read_text(encoding="utf-8"))
            vals.append(d["summary"]["core_ood_answer"])
            params.append(d["n_parameters"])
        wide[kind] = {"seeds": [0, 1], "ood_answer": vals, "mean": statistics.mean(vals),
                      "sample_sd": statistics.stdev(vals), "n_parameters": params[0]}
    out["seed_evidence"]["e15b_wide_bracket_2seed"] = wide
    # Simple pre-registered gate for what may advance to the next scale.
    gate = {}
    gate["rlt_w128_seed_gate"] = {
        "min_success_rate": 0.7,
        "baseline_success_rate": base["success_count_ood_gt_90"] / 10,
        "init05_success_rate": init05["success_count_ood_gt_90"] / 10,
        "passes_baseline": False,
        "passes_init05": init05["success_count_ood_gt_90"] / 10 >= 0.7,
    }
    out["gate"] = gate
    path = Path("results/hangul_core/e79_prescale_core_decision/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["gate"], ensure_ascii=False, indent=2))
    print("WROTE", path)


if __name__ == "__main__":
    main()
