"""Build a smaller E-CoRe candidate by selecting experts from the local Qwen4-35B.

The 35B checkpoint is never distilled from: experts and router rows are
selected from calibration router usage and the remaining 4-7B parameters are
loaded verbatim from the original checkpoint.  PLE (whose n-gram table is
absent locally) is disabled.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding
from transformers.utils import logging as hf_logging

from stream_forward import checkpoint_key

hf_logging.set_verbosity_error()


def select_experts(
    calibration: dict, topk: int
) -> tuple[list[list[int]], dict]:
    counts = calibration["counts"].float()
    weights = calibration["weight_sums"].float()
    n_layers, n_experts = counts.shape
    if not (0 < topk <= n_experts):
        raise ValueError(topk)
    selected: list[list[int]] = []
    coverage = []
    for layer in range(n_layers):
        score = counts[layer] + 1e-6 * weights[layer]
        idx = torch.topk(score, k=topk).indices.sort().values.tolist()
        selected.append([int(x) for x in idx])
        total = counts[layer].sum().item()
        coverage.append(
            float(sum(counts[layer, j].item() for j in idx) / total) if total else 0.0
        )
    meta = {
        "topk": topk,
        "n_layers": n_layers,
        "n_experts_original": n_experts,
        "coverage_mean": float(sum(coverage) / len(coverage)),
        "coverage_min": float(min(coverage)),
        "coverage_max": float(max(coverage)),
        "coverage_per_layer": coverage,
        "selection": selected,
    }
    return selected, meta


class CheckpointReader:
    def __init__(self, model_path: str, index: dict[str, str]):
        self.model_path = Path(model_path)
        self.index = index

    def get(self, key: str) -> torch.Tensor:
        shard = self.index[key]
        # Open/close per call and clone: keeping all shard mmaps alive
        # exhausted Windows' commit limit for the 8.8B top-48 assembly.
        with safe_open(
            str(self.model_path / shard), framework="pt", device="cpu"
        ) as handle:
            return handle.get_tensor(key).clone()

    def get_rows(self, key: str, rows: list[int]) -> torch.Tensor:
        """Slice selected rows without materialising the full expert tensor."""
        shard = self.index[key]
        # A PySafeSlice temporary does not keep the tensor storage alive after
        # it is destroyed on this Windows build; clone before returning.
        with safe_open(
            str(self.model_path / shard), framework="pt", device="cpu"
        ) as handle:
            return handle.get_slice(key)[rows].clone()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=r"D:\cale_weights\qwen4_35b")
    p.add_argument(
        "--calibration",
        default="research/qwen4_core/router_calibration.pt",
    )
    p.add_argument("--topk", type=int, default=24)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--out-dir",
        default="models/ecore4b_qwen4core_top24",
    )
    p.add_argument("--save", action="store_true")
    p.add_argument("--smoke-prompt", default=None)
    p.add_argument("--smoke-tokens", type=int, default=96)
    args = p.parse_args()

    calibration = torch.load(args.calibration, map_location="cpu", weights_only=False)
    selected, selection_meta = select_experts(calibration, args.topk)
    print(
        f"selected top-{args.topk}: mean router coverage "
        f"{selection_meta['coverage_mean']:.3f} "
        f"range {selection_meta['coverage_min']:.3f}-{selection_meta['coverage_max']:.3f}",
        flush=True,
    )

    outer = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    cfg = copy.deepcopy(outer.text_config)
    cfg.ple_layer_ids = []
    cfg.num_experts = args.topk
    cfg.num_experts_per_tok = min(int(cfg.num_experts_per_tok), args.topk)
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    original_index = json.loads(
        Path(args.model_path, "model.safetensors.index.json").read_text(encoding="utf-8")
    )["weight_map"]
    reader = CheckpointReader(args.model_path, original_index)
    device = torch.device(args.device)
    torch.cuda.empty_cache()

    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(cfg)
    model.eval()
    state = {}
    meta_state = model.state_dict()
    t0 = time.time()
    for n, (k, ref) in enumerate(meta_state.items()):
        orig_key = checkpoint_key(k)
        if orig_key not in original_index:
            raise KeyError(f"missing checkpoint key {orig_key}")
        is_gate = k.startswith("model.layers.") and k.endswith(".mlp.gate.weight")
        is_expert = k.startswith("model.layers.") and (
            k.endswith(".mlp.experts.gate_up_proj")
            or k.endswith(".mlp.experts.down_proj")
        )
        if is_gate or is_expert:
            layer = int(k.split(".")[2])
            t = reader.get_rows(orig_key, selected[layer])
        else:
            t = reader.get(orig_key)
        if tuple(t.shape) != tuple(ref.shape):
            raise RuntimeError(f"shape mismatch {k}: {tuple(t.shape)} vs {tuple(ref.shape)}")
        state[k] = t.to(device=device, dtype=torch.bfloat16)
        if n % 200 == 0:
            print(f"loaded {n}/{len(meta_state)} tensors, {time.time() - t0:.1f}s", flush=True)
    print("all state tensors loaded", round(time.time() - t0, 1), "s", flush=True)
    model.load_state_dict(state, assign=True, strict=True)
    del state
    torch.cuda.empty_cache()
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(cfg).to(device)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    print("pruned model params", total_params, f"({total_params / 1e9:.3f}B)", flush=True)
    print(
        "GPU memory allocated",
        round(torch.cuda.memory_allocated() / 1e9, 2),
        "GB",
        flush=True,
    )

    if args.smoke_prompt:
        tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        messages = [
            {"role": "user", "content": args.smoke_prompt},
        ]
        ids = tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        t0 = time.time()
        try:
            with torch.no_grad():
                out = model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    max_new_tokens=args.smoke_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.eos_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            new = out[0, input_ids.shape[1] :]
            text = tok.decode(new, skip_special_tokens=True)
            print(
                f"SMOKE_OUTPUT ({new.shape[0]} tokens, {time.time()-t0:.1f}s):\n{text}",
                flush=True,
            )
        except Exception:
            import traceback
            traceback.print_exc()

    # Save next to the workspace so the model is directly reusable.  Saving
    # after loading proves the assembled model actually instantiated.
    out_dir = Path(args.out_dir)
    if args.save:
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir, safe_serialization=True, max_shard_size="4GB")
        (out_dir / "selection.json").write_text(
            json.dumps(selection_meta, indent=2), encoding="utf-8"
        )
        tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        tok.save_pretrained(out_dir)
        # Keep the remote-code tokenizer files so AutoTokenizer works in core dir.
        for name in [
            "tokenization_qwen4.py",
            "encoding_qwen4.py",
            "qwen4_detector.py",
            "README-tokenizer.md",
            "tiktoken.model",
        ]:
            src = Path(args.model_path, name)
            if src.exists():
                (out_dir / name).write_bytes(src.read_bytes())
        print("saved to", out_dir, flush=True)
    print("BUILD_OK", flush=True)


if __name__ == "__main__":
    main()
